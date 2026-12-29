"""Train the slot memory (``SlotMemory``) on its own, without diffusion.

The dataset is picked by ``data.dataset`` (``"maze"`` default | ``"minecraft"``) through
:func:`src.data.build_world_dataloaders`; the maze path trains identically in two spaces selected by
``data.mode``:
  * ``"latent"``: Wan-VAE frames ``(B, T, 16, 8, 8)`` (``model.latent_ch=16``).
  * ``"pixel"``: raw 0-1 RGB frames ``(B, T, 3, 64, 64)`` (``model.latent_ch=3``).

One forward writes the frames into the memory in order and, at every position, reads one query target
drawn by :func:`sample_targets` (prediction, current, recall, fusion or control). The loss is the read's
MSE, confidence-weighted when the model has a confidence head; the optional terms are listed in
:func:`train_step`.

Usage:
    python -m src.training.train_memory --config-name maze/memory
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import hydra
import numpy as np
import torch
import wandb
from omegaconf import DictConfig
from torch import Tensor

import src.configuration.resolvers as resolvers  # noqa: F401 (registers OmegaConf resolvers)
from src.data import build_world_dataloaders
from src.data.frames import infer_fold, pix_to_lat
from src.metrics.psnr import psnr_from_mse
from src.model.memory import build_memory, get_memory_arch
from src.model.memory.slot.slot_memory import SlotMemory
from src.model.vae.vae_utils import vae_from_cfg
from src.tasks.reversal_common import save_mp4 as _save_mp4
from src.training.inputs import memory_inputs, rebased_c2w_fp32, scene_batch
from src.training.runtime.address_pose import (
    pose_errors,
    pose_smooth_loss,
    pose_targets,
    tile_ray_errors,
    tile_ray_targets,
    tokdec_loss,
    var_cov_losses,
)
from src.training.runtime.model_checkpoint import maybe_resume
from src.training.runtime.optimizer_prep import build_optimizer
from src.training.runtime.run import (
    Batches,
    LrPlan,
    close_run,
    guarded_eval,
    log_eval,
    open_run,
    place_model,
    reduce_avg,
    restores_train_mode,
    resume_stream_seed,
    save_latest,
    save_step,
    sigterm_flag,
    tag_no_weight_decay,
    wrap_ddp,
)
from src.training.runtime.wandb import build_wandb
from src.training.ssm_targets import (
    assign_heldout_queries,
    draw_heldout,
    fusion_eval_targets,
    heldout_eval_targets,
    heldout_to_pixel,
    sample_targets,
    subsample_targets,
)
from src.utils.ddp import maybe_barrier, unwrap
from src.visualization.eval_videos import conf_to_video, gt_pred_diff_videos
from src.visualization.topdown_maze_map import render_topdown_from_poses

_GAP_EDGES = (1, 13, 25, 50, 75, 10**6)  # recall gap (position - target frame) buckets


@dataclass
class _EvalSums:
    """Running sums of one :func:`evaluate` call, over its scenes.

    Attributes:
        target: ``{"next": [MSE sum, scenes]}``; fixed-frame targets report through ``recall`` and ``gap``
            only, since their all-positions mean is confounded by the prediction prefix.
        recall: ``{target: [MSE sum over the gap >= 1 positions, scenes]}``.
        gap: ``{(target, gap bucket start): [MSE sum, scenes]}``.
        nomem: The targets read from a zero state (memory contributes nothing), ``{target: [sum, scenes]}``.
        ilen: The oracle read on shorter prefixes, ``{frames: [sum, scenes]}``: what packing more frames costs.
        writefree: The write-free draft, a non-causal oracle (the state holds the target's own write).
        zero: Predict-zero floor: the latent power every PSNR is measured against.
        fusion: Fixed-seed novel-view eval, ``[MSE sum, scenes, scored-position sum]``.
        heldout: Fixed-seed held-out eval, ``[causal MSE at positions with a passed reserved target,
            write-free MSE at reserved frames, at context frames, scenes, reserved-frame count]``.
        conf: ``[corr(conf, err) sum, conf mean sum, mean count, corr count]`` over next-frame targets. The
            two counts differ because zero-variance conf maps (the zero-init head) are dropped from the corr.
    """

    target: dict = field(default_factory=dict)
    recall: dict = field(default_factory=dict)
    gap: dict = field(default_factory=dict)
    nomem: dict = field(default_factory=dict)
    ilen: dict = field(default_factory=dict)
    writefree: list = field(default_factory=lambda: [0.0, 0])
    zero: list = field(default_factory=lambda: [0.0, 0])
    fusion: list = field(default_factory=lambda: [0.0, 0, 0.0])
    heldout: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0, 0.0])
    conf: list = field(default_factory=lambda: [0.0, 0.0, 0, 0])


def _add_conf_stats(conf_sums: list, conf: Tensor, err: Tensor) -> None:
    """Add one scene's confidence mean and its correlation with the per-cell error to ``conf_sums``.

    A calibrated confidence anti-correlates with the error.
    """
    conf_sums[1] += float(conf.mean())
    conf_sums[2] += 1
    if float(conf.std()) > 1e-6:  # a constant conf map makes corrcoef 0/0 = NaN
        conf_sums[0] += float(torch.corrcoef(torch.stack([conf.flatten(), err.flatten()]))[0, 1])
        conf_sums[3] += 1


def _conf_video(conf: Tensor, n_pix: int) -> np.ndarray:
    """Render a latent-rate confidence ``(1, T, H, W)`` on a decoded timeline of ``n_pix`` frames.

    Through the Wan causal fold (latent 0 alone, then groups of 4); identity in pixel space.
    """
    idx = pix_to_lat(n_pix, conf.shape[1])
    return conf_to_video(conf[0, torch.as_tensor(idx, device=conf.device)])


def _score_targets(
    acc: _EvalSums,
    decoded: dict,
    model,
    specs: list,
    latents: Tensor,
    c2w_norm: Tensor,
    K: Tensor,
    decode,
    dtype,
) -> None:
    """Read every query target of one scene, add its errors to ``acc`` and, with ``decode``, its videos.

    Args:
        acc: The eval's running sums.
        decoded: The scene's videos, added to under ``<target>_gen`` / ``<target>_conf`` (and ``next_gt``).
        model: The memory.
        specs: ``[(name, target indices (B, T))]``: ``next``, then the fixed frames.
        latents: ``(B, T, C, H, W)`` clean frames.
        c2w_norm: Rebased cameras.
        K: Intrinsics.
        decode: ``decode(gt, pred) -> videos``, or None for scalars only.
        dtype: Compute dtype.
    """
    T = latents.shape[1]
    t_idx = torch.arange(T, device=latents.device)
    for name, tgt in specs:
        with torch.autocast("cuda", dtype=dtype):
            mout = model(latents, c2w_norm, K, tgt)

        pred = mout["pred"]  # (B, T, C, H, W)
        conf = mout.get("conf")  # (B, T, H, W) DUSt3R-style confidence | None
        lat_tgt = torch.gather(latents, 1, tgt[:, :, None, None, None].expand_as(latents))
        if name == "next":  # only positions [0, T-1) have a real next frame
            mse = (pred[:, : T - 1].float() - latents[:, 1:].float()).pow(2).mean()
            s = acc.target.setdefault(name, [0.0, 0])
            s[0] += float(mse)
            s[1] += 1
            if conf is not None:
                e = (pred[:, : T - 1].float() - latents[:, 1:].float()).pow(2).mean(2)
                _add_conf_stats(acc.conf, conf[:, : T - 1].float(), e)

        else:
            # Fixed-frame target: only the recall (gap >= 1) overall and per-gap statistics are
            # meaningful. The all-positions mean is confounded by the t < N prediction prefix (frame N
            # is in the future there), so no mse_/psnr_frameN is logged.
            pf = (pred.float() - lat_tgt.float()).pow(2).flatten(2).mean(-1)  # (B, T)
            gap = t_idx - int(tgt[0, 0])  # (T,)
            rmsk = gap >= 1  # recall-only positions (target already written)
            if bool(rmsk.any()):
                rs = acc.recall.setdefault(name, [0.0, 0])
                rs[0] += float(pf[:, rmsk].mean())
                rs[1] += 1

            for lo, hi in zip(_GAP_EDGES[:-1], _GAP_EDGES[1:], strict=True):
                msk = (gap >= lo) & (gap < hi)
                if bool(msk.any()):
                    gs = acc.gap.setdefault((name, lo), [0.0, 0])
                    gs[0] += float(pf[:, msk].mean())
                    gs[1] += 1

        if decode is not None:
            if name == "next":
                vid = decode(latents, pred[:, : T - 1].to(dtype))
                decoded["next_gt"] = vid["gt"]
            else:  # fixed target: gt is the constant target frame; show the generation over t
                vid = decode(lat_tgt.to(dtype), pred[:, 1:].to(dtype))

            decoded[f"{name}_gen"] = vid["pred"]
            if conf is not None:  # confidence heatmap aligned with this target's generation
                csl = conf[:, : T - 1] if name == "next" else conf[:, 1:]
                decoded[f"{name}_conf"] = _conf_video(csl, vid["pred"].shape[0])


def _score_heldout(
    acc: _EvalSums,
    decoded: dict,
    model,
    latents: Tensor,
    c2w_norm: Tensor,
    K: Tensor,
    cfg,
    si: int,
    decode,
    dtype,
) -> None:
    """Score the fixed-seed held-out frames of one scene.

    Reserved frames are never written (``write_mask``); they are read causally from random positions and
    write-free from the context-only memory. The mask is an eval-time input, so any checkpoint scores the
    same reserved set. With ``decode``, the clip read back write-free from the masked memory is added to
    ``decoded``, the hidden frames in a magenta frame.
    """
    B, T = latents.shape[:2]
    ho = heldout_eval_targets(B, T, cfg, latents.device, scene_idx=si)
    if ho is None:
        return

    hm, tgt_ho, ok_ho = ho
    with torch.autocast("cuda", dtype=dtype):
        mo = model(latents, c2w_norm, K, tgt_ho, also_writefree=True, write_mask=~hm)
    l_ho = torch.gather(latents, 1, tgt_ho[:, :, None, None, None].expand_as(latents))
    e_c = (mo["pred"].float() - l_ho.float()).pow(2).flatten(2).mean(-1)  # (B, T)
    e_w = (mo["pred_writefree"][:, 1:].float() - latents[:, 1:].float()).pow(2).flatten(2).mean(-1)
    acc.heldout[0] += float(e_c[ok_ho].mean()) if bool(ok_ho.any()) else 0.0
    acc.heldout[1] += float(e_w[hm[:, 1:]].mean())
    acc.heldout[2] += float(e_w[~hm[:, 1:]].mean())
    acc.heldout[3] += 1
    acc.heldout[4] += float(hm.sum())
    if decode is not None:
        vid = decode(latents.to(dtype), mo["pred_writefree"][:, 1:].to(dtype))
        hid = hm[0].cpu().numpy()
        lat_of = pix_to_lat(vid["pred"].shape[0], T)
        for key in ("pred", "diff5x"):
            v = vid[key].copy()
            for p_ in np.flatnonzero(hid[lat_of]):
                v[p_, :, :6, :] = v[p_, :, -6:, :] = v[p_, :, :, :6] = v[p_, :, :, -6:] = np.array(
                    [210, 70, 220]
                )[:, None, None]
            decoded[f"heldout_wf_{'gen' if key == 'pred' else key}"] = v


def _score_controls(
    acc: _EvalSums,
    model,
    coarse_full_context,
    specs: list,
    latents: Tensor,
    c2w_norm: Tensor,
    K: Tensor,
    dtype,
) -> None:
    """Score the memory-free floor and the short-prefix ceiling of one scene's reads.

    They double the forward count, so the caller runs them on the eval split only.
    """
    T = latents.shape[1]
    t_idx = torch.arange(T, device=latents.device)
    # Floor: zero state and no writes, so the read output is 0 and only the pose seed survives.
    for name, tgt in specs:
        with torch.autocast("cuda", dtype=dtype):
            p_nm = model(latents, c2w_norm, K, tgt, disable_writes=True)["pred"]

        if name == "next":
            e_nm = (p_nm[:, : T - 1].float() - latents[:, 1:].float()).pow(2).mean()
        else:  # recall positions only (gap >= 1), matching the psnr_*_recall convention
            l_t = torch.gather(latents, 1, tgt[:, :, None, None, None].expand_as(latents))
            rm = (t_idx - int(tgt[0, 0])) >= 1
            e_nm = (p_nm.float() - l_t.float()).pow(2).flatten(2).mean(-1)[:, rm].mean()

        ns = acc.nomem.setdefault(name, [0.0, 0])
        ns[0] += float(e_nm)
        ns[1] += 1

    # Ceiling: the same oracle read on shorter prefixes. Only the frame count sharing the
    # fixed-size store changes, so psnr_wf_len008 - psnr_writefree is the cost of packing.
    f_pix = infer_fold(c2w_norm.shape[1], T)  # latent fold, from shapes
    for n_l in (8, 25, 50):
        if n_l >= T:
            continue

        pt_l = f_pix * (n_l - 1) + 1
        with torch.autocast("cuda", dtype=dtype):
            cw_l = coarse_full_context(unwrap(model), latents[:, :n_l], c2w_norm[:, :pt_l], K[:, :pt_l])

        il = acc.ilen.setdefault(n_l, [0.0, 0])
        il[0] += float((cw_l[:, 1:].float() - latents[:, 1:n_l].float()).pow(2).mean())
        il[1] += 1


def _eval_log(acc: _EvalSums, prefix: str, psnr, recall_idxs: list[int]) -> dict:
    """Turn the running sums into the wandb scalars.

    Wandb groups panels by the first path segment, so the per-gap curves get their own top-level group
    (``{prefix}`` and ``{prefix}_gap``).
    """
    log = {}
    for name, (msum, cnt) in acc.target.items():
        mmse = msum / max(1, cnt)
        log[f"{prefix}/mse_{name}"] = mmse
        log[f"{prefix}/psnr_{name}"] = psnr(mmse)

    for name, (rsum, rcnt) in acc.recall.items():
        log[f"{prefix}/psnr_{name}_recall"] = psnr(rsum / max(1, rcnt))

    if acc.writefree[1]:
        log[f"{prefix}/psnr_writefree"] = psnr(acc.writefree[0] / acc.writefree[1])

    if acc.zero[1]:  # trivial floor: predicting 0 everywhere
        log[f"{prefix}/psnr_zero"] = psnr(acc.zero[0] / acc.zero[1])

    if acc.fusion[1]:  # n_fusion is the number of positions scored per scene
        log[f"{prefix}/psnr_fusion"] = psnr(acc.fusion[0] / acc.fusion[1])
        log[f"{prefix}/n_fusion"] = acc.fusion[2] / acc.fusion[1]

    if acc.heldout[3]:  # _wf = reserved frames read from the context-only memory
        log[f"{prefix}/psnr_heldout"] = psnr(acc.heldout[0] / acc.heldout[3])
        log[f"{prefix}/psnr_heldout_wf"] = psnr(acc.heldout[1] / acc.heldout[3])
        log[f"{prefix}/psnr_heldout_wf_ctx"] = psnr(acc.heldout[2] / acc.heldout[3])
        log[f"{prefix}/n_heldout"] = acc.heldout[4] / acc.heldout[3]

    # Memory removed: the floor each metric sits on. psnr_X minus psnr_nomem_X is the memory's share.
    for name, (nsum, ncnt) in acc.nomem.items():
        log[f"{prefix}/psnr_nomem_{name}"] = psnr(nsum / max(1, ncnt))

    for n_l, (isum, icnt) in acc.ilen.items():  # same oracle read, fewer frames sharing the store
        log[f"{prefix}/psnr_wf_len{n_l:03d}"] = psnr(isum / max(1, icnt))

    if acc.conf[2]:
        log[f"{prefix}/conf_mean"] = acc.conf[1] / acc.conf[2]

    if acc.conf[3]:  # corr(conf, err) is negative once the confidence is calibrated
        log[f"{prefix}/conf_err_corr"] = acc.conf[0] / acc.conf[3]

    for (name, lo), (gsum, gcnt) in acc.gap.items():
        log[f"{prefix}_gap/psnr_{name}_gap{lo:03d}"] = psnr(gsum / max(1, gcnt))

    # Matched-gap recall deficit of each mid-sequence target against frame00.
    base = f"frame{0:02d}"
    for r_idx in recall_idxs:
        fN = f"frame{r_idx:02d}"
        if fN == base:
            continue
        for lo in _GAP_EDGES[:-1]:
            kb, kn = (base, lo), (fN, lo)
            if kb in acc.gap and kn in acc.gap:
                pb = psnr(acc.gap[kb][0] / max(1, acc.gap[kb][1]))
                pn = psnr(acc.gap[kn][0] / max(1, acc.gap[kn][1]))
                # dB; negative = mid-frame recalls worse than frame00 at the same gap.
                log[f"{prefix}_gap/deficit_frame{r_idx:02d}_gap{lo:03d}"] = pn - pb

    return log


@restores_train_mode
@torch.no_grad()
def evaluate(
    model,
    ds,
    cfg,
    device,
    dtype,
    enable_viz: bool = True,
    prefix: str = "eval",
    n_scenes: int | None = None,
    pixel_space: bool = False,
) -> tuple[dict, dict]:
    """Score the memory's reads on the eval scenes, with one generation video per query target.

    Scores next-frame, frame-0 and ``cfg.evaluate.recall_frame_idx`` reads (:func:`_score_targets`),
    then per scene the novel-view, write-free, held-out (:func:`_score_heldout`) and, on the eval split,
    control (:func:`_score_controls`) evals.

    Args:
        model: The (unwrapped) memory.
        ds: Eval dataset (per-scene indexed).
        cfg: Hydra config (reads ``cfg.evaluate.*`` and ``cfg.train.*``).
        device: Target device.
        dtype: Compute dtype.
        enable_viz: Decode and log the videos of the first scene (scalars always run).
        prefix: Wandb metric prefix (``eval`` or ``eval_train``).
        n_scenes: Cap on scenes scored; ``None`` scores all.
        pixel_space: Frames are 0-1 RGB rather than latents (no decode, PSNR peak 1).

    Returns:
        ``(log, decoded)``: the wandb-ready scalar and video dict, and the raw ``(T, 3, H, W)`` uint8
        videos for an offline eval driver to write to disk.
    """
    model.eval()
    # PSNR peak: 0-1 RGB in pixel space, ~[-1, 1] Wan latents otherwise.
    psnr = partial(psnr_from_mse, max_val=1.0 if pixel_space else 2.0)
    m: SlotMemory = unwrap(model)
    coarse_full_context = get_memory_arch(cfg.model).coarse_full_context
    fpc = m.frames_per_chunk
    ridx = cfg.evaluate.get("recall_frame_idx", 25)
    recall_idxs = [int(ridx)] if isinstance(ridx, (int, float)) else [int(x) for x in ridx]
    n = len(ds) if n_scenes is None else min(len(ds), n_scenes)
    acc = _EvalSums()
    decoded = {}

    for si in range(n):
        sample = ds[si]
        batch = scene_batch(sample)
        latents, c2w_norm, K = memory_inputs(
            batch, device, dtype, cam_fp32=bool(cfg.train.get("cam_fp32", False))
        )
        B, T = latents.shape[:2]
        acc.zero[0] += float(latents.float().pow(2).mean())
        acc.zero[1] += 1

        t_idx = torch.arange(T, device=device)
        specs = [("next", (t_idx + 1).clamp(max=T - 1)[None].expand(B, T))]
        for idx in dict.fromkeys([0, *recall_idxs]):  # zero-padded names so wandb sorts cleanly
            if idx < T:
                specs.append((f"frame{idx:02d}", torch.full((B, T), idx, dtype=torch.long, device=device)))

        do_viz = si == 0 and enable_viz

        # Latents need the VAE decoder to render RGB; pixel space is already RGB.
        vae_dec = None
        if do_viz and not pixel_space:
            # vae_from_cfg also reads the VAE's kind / frame_stride, so a non-Wan decoder (MilliVid's)
            # is not sent through the Wan-only latent statistics.
            vae_dec = vae_from_cfg(cfg.evaluate)[1]

        viz_ok = do_viz and (pixel_space or vae_dec is not None)
        decode = (
            partial(gt_pred_diff_videos, vae_dec=vae_dec, fpc=fpc, size=256, pixel_space=pixel_space)
            if viz_ok
            else None
        )
        _score_targets(acc, decoded, model, specs, latents, c2w_norm, K, decode, dtype)

        # Top-down maze map from the layout and agent pose baked into the shards, on the decoded
        # timeline. Skipped if the sample lacks the poses or on any render error.
        if viz_ok and "agent_pos" in sample and "maze_layout" in sample:
            try:
                td = render_topdown_from_poses(
                    sample["maze_layout"], sample["agent_pos"], sample["agent_dir"], T, size=256
                )
                gen_lens = [v.shape[0] for k_, v in decoded.items() if k_.endswith(("_gen", "_gt"))]
                t_pix = gen_lens[0] if gen_lens else 4 * T - 3
                decoded["maze_topdown"] = td[pix_to_lat(t_pix, T)]
            except Exception as e:  # noqa: BLE001 -- map is optional, never fatal to eval
                print(f"  [eval viz] map skipped: {e}")

        # Fixed-seed novel-view eval: the fusion regime the trainer optimizes, on targets identical
        # across models and eval steps (train/psnr_fusion moves with each step's random draw). Stride-1
        # latents (T == pixel T) already sit on the query grid: no Wan 4x remap, as in pixel space.
        fus = fusion_eval_targets(
            B, int(c2w_norm.shape[1]), c2w_norm, K, cfg, device, pixel_space or int(c2w_norm.shape[1]) == T
        )
        if fus is not None and bool(fus[1].any()):
            tgt_f, msk_f = fus
            with torch.autocast("cuda", dtype=dtype):
                pred_f = model(latents, c2w_norm, K, tgt_f)["pred"]

            l_f = torch.gather(latents, 1, tgt_f[:, :, None, None, None].expand_as(latents))
            err_f = (pred_f.float() - l_f.float()).pow(2).flatten(2).mean(-1)  # (B, T)
            acc.fusion[0] += float(err_f[msk_f].mean())
            acc.fusion[1] += 1
            acc.fusion[2] += float(msk_f.sum())

        # Write-free draft: read [1, T) from the full frozen memory, the regime the DiT's draft runs
        # in. It differs from active-write recall only through disable_writes, so a large
        # psnr_writefree-vs-recall gap flags an out-of-distribution frozen-state read.
        with torch.autocast("cuda", dtype=dtype):
            coarse_wf = coarse_full_context(m, latents, c2w_norm, K)  # (B, T, ...); frame 0 = ground truth

        acc.writefree[0] += float((coarse_wf[:, 1:].float() - latents[:, 1:].float()).pow(2).mean())
        acc.writefree[1] += 1

        _score_heldout(acc, decoded, model, latents, c2w_norm, K, cfg, si, decode, dtype)
        if prefix == "eval":
            _score_controls(acc, model, coarse_full_context, specs, latents, c2w_norm, K, dtype)

    model.train()
    torch.cuda.empty_cache()

    log = _eval_log(acc, prefix, psnr, recall_idxs)
    for name, vid in decoded.items():
        log[f"{prefix}_vis/{name}"] = wandb.Video(vid, fps=8, format="mp4")

    return log, decoded


def _param_breakdown(model: torch.nn.Module) -> dict[str, int]:
    """Count parameters per top-level component (the first segment of the parameter name).

    Returns:
        ``{"total": N, "<component>": n, ...}``: the grand total, then each component, largest first.
    """
    counts: dict[str, int] = {}
    for name, p in model.named_parameters():
        top = name.split(".", 1)[0]
        counts[top] = counts.get(top, 0) + p.numel()
    ordered = dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
    return {"total": sum(counts.values()), **ordered}


# Interval sums of the per-step scalars; `n` counts the steps.
_RUN_KEYS = (
    "loss", "loss_future", "loss_current", "loss_fusion", "loss_control", "loss_recall",
    "loss_writefree", "loss_read_entropy", "loss_addr_pose", "loss_addr_reg", "loss_addr_smooth",
    "addr_pos_err", "addr_fwd_deg", "conf_mean", "revisit_frac", "fusion_frac", "control_frac",
    "n_future", "n_fusion", "loss_heldout", "loss_heldout_past", "loss_heldout_future",
    "loss_writefree_heldout", "loss_writefree_ctx", "n_heldout", "loss_pool_recon", "n",
)  # fmt: skip


@dataclass(frozen=True)
class StepKnobs:
    """What the training step reads once per run rather than once per step.

    Resolved once because DDP ``static_graph`` records the used-parameter set on the first iteration: a
    weight that changes (in particular 0 -> nonzero) mid-run would either error or silently skip the
    all-reduce.

    Attributes:
        pixel_space: Raw 0-1 RGB frames (``data.mode: pixel``) rather than latents.
        read_entropy_always: ``train.lambda_read_entropy > 0``: the read entropy is needed on every step.
        lam: The address-aux weights ``train.lambda_addr_{pose,var,cov,tokdec,smooth}``.
        addr_target: ``"pose"`` (every region token regresses its frame's camera pose) or ``"tile_rays"``
            (each token regresses where its own image tile looks).
        lam_rec: ``train.lambda_pool_recon``, the weight of the write tokens' memory-free reconstruction.
        ho_frac: Share of frames reserved as held-out targets (context / target split); 0 draws no RNG.
        ho_block: Length of a reserved run.
        p_ho: Probability that a position queries a held-out frame.
        ho_wf_w: Weight of the reserved frames in the write-free loss.
        ho_queries: Guaranteed causal queries per reserved frame.
        ho_gap: Minimum written frames between reserved runs.
        ho_plain: Plain MSE on the held-out terms, exempt from the confidence weight.
    """

    pixel_space: bool
    read_entropy_always: bool
    lam: dict[str, float]
    addr_target: str
    lam_rec: float
    ho_frac: float
    ho_block: int
    p_ho: float
    ho_wf_w: float
    ho_queries: int
    ho_gap: int
    ho_plain: bool

    @classmethod
    def read(cls, cfg: DictConfig, m_, pixel_space: bool) -> StepKnobs:
        """Read the knobs from ``cfg.train`` and check them against the (unwrapped) model ``m_``."""
        lam = {
            k: float(cfg.train.get(f"lambda_addr_{k}", 0.0))
            for k in ("pose", "var", "cov", "tokdec", "smooth")
        }
        if m_.use_pose_decoder and lam["pose"] <= 0.0:
            raise ValueError(
                "model.pose_decoder=true needs train.lambda_addr_pose > 0: the decoder would get no "
                "gradient on any step, which DDP find_unused_parameters=False rejects."
            )
        addr_target = str(cfg.train.get("addr_pose_target", "pose"))
        assert addr_target in ("pose", "tile_rays"), addr_target
        if addr_target == "tile_rays":
            assert getattr(m_, "pool_tiles", None) is not None, (
                "train.addr_pose_target=tile_rays needs model.pool_tiles"
            )
        lam_rec = float(cfg.train.get("lambda_pool_recon", 0.0))
        assert (lam_rec > 0.0) == bool(getattr(m_, "pool_recon_aux", False)), (
            "train.lambda_pool_recon > 0 iff model.pool_recon_aux (the aux detok must be used on every step under DDP)"
        )

        return cls(
            pixel_space=pixel_space,
            read_entropy_always=float(cfg.train.get("lambda_read_entropy", 0.0)) > 0.0,
            lam=lam,
            addr_target=addr_target,
            lam_rec=lam_rec,
            ho_frac=float(cfg.train.get("heldout_frac", 0.0)),
            ho_block=int(cfg.train.get("heldout_block", 1)),
            p_ho=float(cfg.train.get("p_heldout", 0.0)),
            ho_wf_w=float(cfg.train.get("heldout_wf_weight", 1.0)),
            ho_queries=int(cfg.train.get("heldout_queries", 0)),
            ho_gap=int(cfg.train.get("heldout_gap", 1)),
            ho_plain=bool(cfg.train.get("heldout_plain_mse", False)),
        )


def train_step(
    model, batch: dict, cfg: DictConfig, knobs: StepKnobs, step: int, device, dtype
) -> tuple[Tensor, dict]:
    """Run one forward of the mixed read objective and its auxiliary losses.

    Optional terms, each off at weight 0: a write-free second pass that reads every frame from the full
    frozen memory (the regime the DiT's draft runs in), held-out frames that are never written, the
    address-geometry auxiliaries of the pose decoder, a read-entropy hinge, and the write tokens' own
    reconstruction.

    Args:
        model: The (possibly DDP-wrapped) memory.
        batch: One training batch.
        cfg: Hydra config; the per-step probabilities and weights are read from ``cfg.train``.
        knobs: The per-run constants.
        step: Training step (anneals ``p_fusion``).
        device: This rank's device.
        dtype: The autocast dtype.

    Returns:
        ``(loss, stats)``: the loss to backpropagate, and the detached scalars to add to the interval sums
        (keyed like them).
    """
    m_ = unwrap(model)
    lam, pixel_space = knobs.lam, knobs.pixel_space
    latents, c2w_norm, K = memory_inputs(
        batch, device, dtype, cam_fp32=bool(cfg.train.get("cam_fp32", False))
    )
    B, T = c2w_norm.shape[:2]  # T at the camera (pixel) rate, the rate the targets are sampled at
    # Reserved frames at the latent rate (the write mask is per latent frame); the sampler gets the
    # pixel-rate mask through the Wan owner map, so its kept p* slot and the latent label agree.
    heldout_lat = draw_heldout(B, latents.shape[1], knobs.ho_frac, knobs.ho_block, device, gap=knobs.ho_gap)
    # Latents at the pixel rate (temporal_stride 1, e.g. MilliVid shards): the latent mask is the pixel mask.
    no_fold = T == latents.shape[1]
    heldout_px = (
        heldout_lat if heldout_lat is None or pixel_space or no_fold else heldout_to_pixel(heldout_lat, T)
    )
    write_mask = None if heldout_lat is None else ~heldout_lat
    # Pose targets need the fp32 cameras.
    c2w32 = rebased_c2w_fp32(batch, device) if lam["pose"] > 0.0 else None
    # p_fusion ramps up linearly over fusion_warmup_steps.
    fusion_warmup = int(cfg.train.get("fusion_warmup_steps", 5000))
    fusion_ramp = min(1.0, step / max(1, fusion_warmup))
    m_.compute_read_entropy = knobs.read_entropy_always

    target, tinfo = sample_targets(
        B,
        T,
        device,
        p_future=float(cfg.train.get("p_future", 0.5)),
        p_current=float(cfg.train.get("p_current", 0.1)),
        p_fusion=float(cfg.train.get("p_fusion", 0.0)) * fusion_ramp,
        p_control=float(cfg.train.get("p_control", 0.0)),
        c2w_norm=c2w_norm,
        K=K,
        pos_eps=float(cfg.train.get("revisit_pos_eps", 0.06)),
        head_cos=float(cfg.train.get("revisit_head_cos", 0.9)),
        cov_k=int(cfg.train.get("fusion_cov_k", 2)),
        probe_depths=tuple(cfg.train.get("fusion_probe_depths", [0.5, 1.0, 2.0])),
        cov_depth_max=float(cfg.train.get("fusion_cov_depth_max", 3.0)),
        head_cos_fus=float(cfg.train.get("fusion_head_cos", -1.0)),
        min_gap=int(cfg.train.get("revisit_min_gap", 0)),
        fusion_max_horizon=int(cfg.train.get("fusion_max_horizon", 0)),
        probe_level_pitch=(
            float(cfg.data.get("camera_pitch_deg", 0.0))
            if bool(cfg.train.get("fusion_probe_level", False))
            else 0.0
        ),
        p_heldout=knobs.p_ho,
        heldout=heldout_px,
    )
    if not pixel_space and not no_fold:
        # Map the pixel-rate targets onto the latent grid the model queries (Wan 4x fold only;
        # stride-1 latents already sit on that grid).
        target, tinfo = subsample_targets(target, tinfo, subsample_factor=4)
    # Every reserved frame gets heldout_queries later positions (the fold cannot lose them: this
    # runs on the grid the model queries).
    target, tinfo = assign_heldout_queries(target, tinfo, heldout_lat, knobs.ho_queries)

    is_future, is_current = tinfo["is_future"], tinfo["is_current"]
    is_fusion, is_control = tinfo["is_fusion"], tinfo["is_control"]
    is_heldout = tinfo["is_heldout"]

    # Write-free pass: a second read-only pass (every frame read from the frozen full memory) supervised
    # against the ground truth, the regime the DiT's draft runs in. Constant across steps (static_graph).
    lambda_wf = float(cfg.train.get("lambda_writefree", 0.0))
    also_wf = lambda_wf > 0.0

    with torch.autocast("cuda", dtype=dtype):
        out = model(
            latents,
            c2w_norm,
            K,
            target,
            also_writefree=also_wf,
            write_mask=write_mask,
            read_entropy_noise=float(cfg.train.get("read_entropy_noise", 0.0))
            if knobs.read_entropy_always
            else 0.0,
        )
        pred = out["pred"]  # (B, T, C, H, W) per-frame target read-out
        conf = out.get("conf")  # (B, T, H, W) DUSt3R-style confidence; None when model.conf_head is off
        conf_alpha = float(cfg.train.get("conf_alpha", 0.2))
        # conf_err_floor caps the confidence a pixel can earn (0 = plain DUSt3R loss).
        conf_floor = float(cfg.train.get("conf_err_floor", 0.0))
        # conf_blend adds plain MSE: loss = err + blend * conf_term (null = confidence term only).
        conf_blend = cfg.train.get("conf_blend", None)
        idx = target[:, :, None, None, None].expand_as(latents)
        tgt_lat = torch.gather(latents, 1, idx)  # (B, T, C, H, W)
        per_pix = (pred.float() - tgt_lat.float()).pow(2).mean(dim=2)  # (B, T, H, W)
        per_frame = per_pix.flatten(2).mean(-1)  # (B, T) plain MSE (logging/PSNR splits)
        # Control targets (never co-observed, so unfusable) are measured only: they stay out of the
        # backprop, so they do not push the read toward the blur of unseen content.
        train_w = (~is_control).float()
        if conf is None:
            loss_rw = (per_frame * train_w).sum() / train_w.sum().clamp_min(1.0)
        else:
            # Confidence-weighted regression (DUSt3R / CUT3R): err * conf - alpha * log(conf) per pixel.
            cl = (per_pix + conf_floor) * conf.float() - conf_alpha * conf.float().log()
            if conf_blend is not None:
                cl = per_pix + float(conf_blend) * cl
            pp = cl.flatten(2).mean(-1)  # (B, T)
            if knobs.ho_plain and heldout_lat is not None:
                pp = torch.where(is_heldout, per_frame, pp)  # held-out positions: plain MSE
            loss_rw = (pp * train_w).sum() / train_w.sum().clamp_min(1.0)

        loss_wf = mse_wf = loss_rw.new_zeros(())
        if also_wf:
            # pred_writefree: (B, T, C, H, W), frame 0 is the ground-truth copy; supervise the reads [1, T).
            cwf = out["pred_writefree"]
            err_wf = (cwf[:, 1:].float() - latents[:, 1:].float()).pow(2).mean(dim=2)
            mse_wf = err_wf.mean()  # plain MSE: loss_writefree/psnr_writefree log this, not the conf loss
            conf_wf = out.get("conf_writefree")
            if conf_wf is None:
                loss_wf = mse_wf
            else:
                cw = conf_wf[:, 1:].float()
                cl_wf = (err_wf + conf_floor) * cw - conf_alpha * cw.log()
                if conf_blend is not None:
                    cl_wf = err_wf + float(conf_blend) * cl_wf
                loss_wf = cl_wf.mean()
            if heldout_lat is not None:
                # Reserved frames are read from a memory that never held them;
                # heldout_wf_weight weighs them against the context frames' oracle reads.
                per_wf = (err_wf if conf_wf is None else cl_wf).flatten(2).mean(-1)  # (B, T-1)
                if knobs.ho_plain and conf_wf is not None:
                    per_wf = torch.where(heldout_lat[:, 1:], err_wf.flatten(2).mean(-1), per_wf)
                w_wf = torch.ones_like(per_wf).masked_fill(heldout_lat[:, 1:], knobs.ho_wf_w)
                loss_wf = (per_wf * w_wf).sum() / w_wf.sum().clamp_min(1.0)

        loss = loss_rw + lambda_wf * loss_wf

        # Write-token reconstruction (pool_recon_aux): the pooled code decoded without the memory.
        loss_rec = loss_rw.new_zeros(())
        rec = out.get("pred_pool_recon")
        if rec is not None and knobs.lam_rec > 0.0:
            rec_frames = out.get("pool_recon_frames")  # set when the aux decoded a frame subset
            rec_gt = latents if rec_frames is None else latents[:, rec_frames]
            loss_rec = (rec.float() - rec_gt.float()).pow(2).mean()
            loss = loss + knobs.lam_rec * loss_rec

        # Read-entropy hinge: penalize only the layers whose write-free read entropy exceeds the target
        # (uniform, query-invariant reads). Computed on the write-free pass (needs lambda_writefree > 0).
        lambda_ent = float(cfg.train.get("lambda_read_entropy", 0.0))
        ent_target = float(cfg.train.get("read_entropy_target_nats", 3.0))
        loss_ent = loss.new_zeros(())
        ent_pl = out.get("read_entropy_per_layer")
        if lambda_ent > 0.0 and ent_pl is not None:
            loss_ent = (ent_pl - ent_target).clamp_min(0.0).mean()
            loss = loss + lambda_ent * loss_ent

    # Address-geometry auxiliary losses (model.pose_decoder), see runtime/address_pose.py. Outside
    # autocast: bf16 is too coarse for the decoder and the covariance.
    loss_pose = loss_var = loss_cov = loss_tok = loss_smooth = loss.new_zeros(())
    pos_err_m = fwd_err_d = loss.new_zeros(())
    addr_pose = out.get("addr_pose")
    if addr_pose is not None:
        # Target units: t / (origin_scale * cam_trans_scale), independent of which of the two carries
        # the scale.
        pose_scale = m_.plucker_origin_scale * float(getattr(m_, "cam_trans_scale", 1.0))
        if knobs.addr_target == "tile_rays":
            # Per-token targets: the tile's mean ray direction and footprints, per fold camera.
            K32 = batch["intrinsics"].to(device, torch.float32)
            tgt_pose = tile_ray_targets(
                c2w32,
                K32,
                latents.shape[1],
                addr_pose.shape[-2],
                m_.patch_grid,
                m_.pool_tiles,
                pose_scale,
            )
            tgt_b = tgt_pose[:, :, :, None].expand_as(addr_pose)  # (B, T, K, H, n, 9)
        else:
            tgt_pose = pose_targets(c2w32, latents.shape[1], pose_scale, addr_pose.shape[-2])
            tgt_b = tgt_pose[:, :, None, None].expand_as(addr_pose)
        loss_pose = (addr_pose - tgt_b).pow(2).mean()
        addr32 = out["addr"].float()
        if lam["var"] > 0.0 or lam["cov"] > 0.0:
            # model.addr_whiten_pre_bypass: whiten the encoder part only (out["addr_whiten"]), not the bypass.
            loss_var, loss_cov = var_cov_losses(
                out["addr_whiten"].float() if "addr_whiten" in out else addr32
            )
        if lam["tokdec"] > 0.0:
            loss_tok = tokdec_loss(addr32)
        if lam["smooth"] > 0.0:
            loss_smooth = pose_smooth_loss(
                addr32,
                out["c2w_lat"],
                pos_eps=float(cfg.train.get("revisit_pos_eps", 0.4)),
                head_cos=float(cfg.train.get("revisit_head_cos", 0.9)),
            )

        loss = (
            loss
            + lam["pose"] * loss_pose
            + lam["var"] * loss_var
            + lam["cov"] * loss_cov
            + lam["tokdec"] * loss_tok
            + lam["smooth"] * loss_smooth
        )
        with torch.no_grad():  # interpretable units: world units and degrees on the owner pose
            # tile_rays: addr_pos_err = near-footprint error (blocks), addr_fwd_deg = tile-ray angle
            errs = tile_ray_errors if knobs.addr_target == "tile_rays" else pose_errors
            pe, fd = errs(addr_pose[..., -1, :], tgt_b[..., -1, :], pose_scale)
            pos_err_m, fwd_err_d = pe.mean(), fd.mean()

    # Split the mixed loss for logging only (the backprop is on ``loss``).
    with torch.no_grad():
        pf = per_frame.detach()
        is_recall = ~is_future & ~is_current & ~is_fusion & ~is_control & ~is_heldout
        loss_future = pf[is_future].mean() if bool(is_future.any()) else pf.new_zeros(())
        loss_current = pf[is_current].mean() if bool(is_current.any()) else pf.new_zeros(())
        loss_fusion = pf[is_fusion].mean() if bool(is_fusion.any()) else pf.new_zeros(())
        loss_control = pf[is_control].mean() if bool(is_control.any()) else pf.new_zeros(())
        loss_recall = pf[is_recall].mean() if bool(is_recall.any()) else pf.new_zeros(())
        conf_mean = conf.detach().float().mean() if conf is not None else pf.new_zeros(())
        # Held-out reads (target < t by construction, so the past/future split is a consistency check).
        t_lat = torch.arange(pf.shape[1], device=pf.device)[None]
        ho_past, ho_fut = is_heldout & (target < t_lat), is_heldout & (target > t_lat)
        loss_heldout = pf[is_heldout].mean() if bool(is_heldout.any()) else pf.new_zeros(())
        loss_heldout_past = pf[ho_past].mean() if bool(ho_past.any()) else pf.new_zeros(())
        loss_heldout_future = pf[ho_fut].mean() if bool(ho_fut.any()) else pf.new_zeros(())
        mse_wf_ho = mse_wf_ctx = pf.new_zeros(())
        if also_wf and heldout_lat is not None:
            e_wf, hm1 = err_wf.detach().flatten(2).mean(-1), heldout_lat[:, 1:]  # (B, T-1)
            mse_wf_ho = e_wf[hm1].mean() if bool(hm1.any()) else pf.new_zeros(())
            mse_wf_ctx = e_wf[~hm1].mean() if bool((~hm1).any()) else pf.new_zeros(())

    stats = {
        "loss_future": loss_future,
        "loss_current": loss_current,
        "loss_fusion": loss_fusion,
        "loss_control": loss_control,
        "loss_recall": loss_recall,
        "loss_writefree": mse_wf.detach(),
        "loss_read_entropy": loss_ent.detach(),
        "loss_addr_pose": loss_pose.detach(),
        # var/cov/tokdec share one panel: separately they only matter if one of them diverges.
        "loss_addr_reg": (lam["var"] * loss_var + lam["cov"] * loss_cov + lam["tokdec"] * loss_tok).detach(),
        "loss_addr_smooth": loss_smooth.detach(),
        "addr_pos_err": pos_err_m,
        "addr_fwd_deg": fwd_err_d,
        "conf_mean": conf_mean,
        "revisit_frac": tinfo["revisit_frac"],
        "fusion_frac": tinfo["fusion_frac"],
        "control_frac": tinfo["control_frac"],
        "n_future": is_future.sum(),
        "n_fusion": is_fusion.sum(),
        "loss_heldout": loss_heldout,
        "loss_heldout_past": loss_heldout_past,
        "loss_heldout_future": loss_heldout_future,
        "loss_writefree_heldout": mse_wf_ho,
        "loss_writefree_ctx": mse_wf_ctx,
        "n_heldout": is_heldout.sum(),
        "loss_pool_recon": loss_rec.detach(),
    }

    return loss, stats


def _scheduled_eval(
    model, eval_ds, train_ds, cfg: DictConfig, device, dtype, step: int, pixel_space: bool, out_dir: Path
) -> dict:
    """Score the eval scenes and four train scenes (``eval_train/*``); return the merged log.

    The eval scenes get their videos every ``evaluate.viz_every_N_evals``-th eval; they render in both
    spaces (latents decode through the VAE, pixels are used directly) and are also written under
    ``<run dir>/eval/step_NNNNNN/videos``.
    """
    viz_n = max(1, int(cfg.evaluate.get("viz_every_N_evals", 1)))
    enable_viz = (step // int(cfg.evaluate.every_steps)) % viz_n == 0
    elog, edec = evaluate(
        model,
        eval_ds,
        cfg,
        device,
        dtype,
        enable_viz=enable_viz,
        pixel_space=pixel_space,
    )
    if enable_viz and edec:
        vdir = out_dir / "eval" / f"step_{step:06d}" / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        for vn, vv in edec.items():
            _save_mp4(np.asarray(vv), vdir / f"{vn}.mp4", 8)
    etlog, _ = evaluate(
        model,
        train_ds,
        cfg,
        device,
        dtype,
        enable_viz=False,
        prefix="eval_train",
        n_scenes=4,
        pixel_space=pixel_space,
    )
    elog.update(etlog)

    return elog


def _in_eval_line(key: str, value) -> bool:  # noqa: ARG001 -- log_eval's filter signature
    """Keep the eval PSNRs, without the per-gap curves, in the printed eval line."""
    return key.startswith("eval/psnr") and "_gap" not in key


@hydra.main(version_base=None, config_path="../../configs", config_name="maze/memory")
def main(cfg: DictConfig):
    """Train the slot memory on the maze or LoopCraft (the mixed read objective of the module docstring).

    Hydra entry point. DDP-aware (no-op outside torchrun), resume-friendly (SIGTERM saves ``latest.pt``).
    """
    run = open_run(cfg, "memory", rank_seed=True)
    device, dtype, is_main = run.device, run.dtype, run.is_main

    model = place_model(run, build_memory(cfg.model))
    model.gradient_checkpointing = bool(cfg.train.gradient_checkpointing)

    n_params = _param_breakdown(model)  # model not yet DDP-wrapped
    if is_main:
        brk = ", ".join(f"{k}={v / 1e6:.2f}" for k, v in n_params.items())
        print(f"world_size={run.world} rank={run.rank} local_rank={run.local_rank} params (M): {brk}")

    # The loader already splits its shards across nodes and workers; no DistributedSampler under DDP.
    train_loader, train_ds, eval_ds = build_world_dataloaders(
        cfg.data, seed=resume_stream_seed(run), train_batch_size=int(cfg.train.batch_size)
    )
    # Pixel space (0-1 RGB, latent_ch=3) or latent space; data.mode and model.latent_ch must agree.
    pixel_space = str(cfg.data.get("mode", "pixel")) == "pixel"
    # PSNR peak: 0-1 RGB in pixel space, ~[-1, 1] Wan latents otherwise.
    psnr = partial(psnr_from_mse, max_val=1.0 if pixel_space else 2.0)
    if pixel_space != (model.latent_ch == 3):
        raise ValueError(
            f"data.mode={cfg.data.get('mode', 'pixel')!r} implies pixel_space={pixel_space}, "
            f"but model.latent_ch={model.latent_ch} (pixel space requires latent_ch=3)"
        )

    if is_main:
        print(
            f"streaming {'raw-pixel' if pixel_space else 'latent'} train; "
            f"eval scenes={len(eval_ds)} T={train_ds.num_frames}"
        )

    tag_no_weight_decay(run, model)
    optim = build_optimizer(model, cfg, is_main=is_main)
    max_steps = int(cfg.train.max_steps)
    # Early-stop bound: halt at stop_steps while the LR schedule still targets max_steps (so a run cut
    # short matches the head of a full run and can resume to it). null / unset = no early stop.
    _ss = cfg.train.get("stop_steps", None)
    stop_steps = min(int(_ss), max_steps) if _ss is not None else max_steps

    start_step, resume_run_id, schedule_offset = maybe_resume(cfg, model, optim)
    lr_plan = LrPlan.read(cfg, optim, start_step, schedule_offset)
    wandb_step_offset = schedule_offset  # the wandb axis follows the schedule axis
    if is_main:
        lr_plan.announce("memory")

    use_static = getattr(unwrap(model), "pool_K", None) is not None
    model = wrap_ddp(run, model, find_unused_parameters=False, static_graph=use_static)
    run_id = build_wandb(cfg, unwrap(model), run.out_dir, resume_run_id, is_main, n_params=n_params)
    stop = sigterm_flag()

    save_steps = int(cfg.logger.save_steps)
    model.train()
    knobs = StepKnobs.read(cfg, unwrap(model), pixel_space)

    batches = Batches(train_loader)
    t_log = time.time()
    running = dict.fromkeys(_RUN_KEYS, 0.0)
    saved = {"run_id": run_id, "schedule_offset": schedule_offset, "ema": None, "require_finite": False}

    for step in range(start_step, stop_steps + 1):
        if stop[0]:
            if is_main:
                print(f"SIGTERM at step {step} -- saving latest (state @ step {step - 1})")
                save_latest(run, model, optim, step - 1, **saved)

            maybe_barrier()
            break

        batch = batches.next()
        lr = lr_plan.set(optim, step)

        loss, stats = train_step(model, batch, cfg, knobs, step, device, dtype)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
        optim.step()

        running["loss"] += float(loss.detach())
        for key, value in stats.items():
            running[key] += float(value)

        running["n"] += 1

        if step % int(cfg.logger.log_interval) == 0:
            dt = time.time() - t_log
            # An average of rank means, plus the last step's gradient norm.
            nn_ = max(1, running["n"])
            means = {k: running[k] / nn_ for k in _RUN_KEYS if k != "n"}
            ls = reduce_avg(means | {"gnorm": float(gnorm)}, device)
            log = {
                "train/loss": ls["loss"],
                "train/loss_future": ls["loss_future"],
                "train/loss_current": ls["loss_current"],
                "train/loss_recall": ls["loss_recall"],
                "train/grad_norm": ls["gnorm"],
                "train/loss_writefree": ls["loss_writefree"],
                "train/loss_fusion": ls["loss_fusion"],
                "train/loss_control": ls["loss_control"],
                "train/psnr_future": psnr(max(ls["loss_future"], 1e-12)),
                "train/psnr_current": psnr(max(ls["loss_current"], 1e-12)),
                "train/psnr_recall": psnr(max(ls["loss_recall"], 1e-12)),
                # The chunked kernel here against the recurrent one in eval/psnr_writefree: close, not
                # identical.
                "train/psnr_writefree": psnr(max(ls["loss_writefree"], 1e-12)),
                "train/psnr_fusion": psnr(max(ls["loss_fusion"], 1e-12)),
                "train/psnr_control": psnr(max(ls["loss_control"], 1e-12)),
                "train/revisit_frac": ls["revisit_frac"],
                "train/fusion_frac": ls["fusion_frac"],
                "train/control_frac": ls["control_frac"],
                "train/loss_read_entropy": ls["loss_read_entropy"],
                "train/conf_mean": ls["conf_mean"],
                "train/loss_addr_pose": ls["loss_addr_pose"],
                "train/loss_addr_reg": ls["loss_addr_reg"],
                "train/loss_addr_smooth": ls["loss_addr_smooth"],
                "train/addr_pos_err": ls["addr_pos_err"],
                "train/addr_fwd_deg": ls["addr_fwd_deg"],
                "train/n_future": ls["n_future"],
                "train/n_fusion": ls["n_fusion"],
                "train/lr": lr,
                "train/steps_per_sec": int(cfg.logger.log_interval) / max(dt, 1e-6),
                "train/step": step + wandb_step_offset,
            }
            if knobs.ho_frac > 0.0:  # held-out target frames; logged only when the split is on
                log.update(
                    {
                        "train/loss_heldout": ls["loss_heldout"],
                        "train/psnr_heldout": psnr(max(ls["loss_heldout"], 1e-12)),
                        "train/loss_heldout_past": ls["loss_heldout_past"],
                        "train/loss_heldout_future": ls["loss_heldout_future"],
                        "train/loss_writefree_heldout": ls["loss_writefree_heldout"],
                        "train/psnr_writefree_heldout": psnr(max(ls["loss_writefree_heldout"], 1e-12)),
                        "train/loss_writefree_ctx": ls["loss_writefree_ctx"],
                        "train/n_heldout": ls["n_heldout"],
                    }
                )
            if knobs.lam_rec > 0.0:  # write-token reconstruction (pool_recon_aux)
                log["train/loss_pool_recon"] = ls["loss_pool_recon"]
                log["train/psnr_pool_recon"] = psnr(max(ls["loss_pool_recon"], 1e-12))

            if is_main:
                wandb.log(log, step=step + wandb_step_offset)
                print(
                    f"step {step:6d} | loss {log['train/loss']:.4f} "
                    f"| future {log['train/loss_future']:.4f} "
                    f"| cur {log['train/loss_current']:.4f} "
                    f"| recall {log['train/loss_recall']:.4f} "
                    f"| fus {log['train/loss_fusion']:.4f} "
                    f"| ctl {log['train/loss_control']:.4f} "
                    f"| wfree {log['train/loss_writefree']:.4f} "
                    f"| rev% {log['train/revisit_frac']:.2f} "
                    f"| fus% {log['train/fusion_frac']:.2f} "
                    f"| gnorm {log['train/grad_norm']:.2f} | lr {lr:.2e} "
                    f"| {log['train/steps_per_sec']:.2f} it/s"
                    + ("" if knobs.ho_frac <= 0.0 else f" | ho {log['train/loss_heldout']:.4f}")
                )

            running = dict.fromkeys(_RUN_KEYS, 0.0)
            t_log = time.time()

        if step % int(cfg.evaluate.every_steps) == 0:
            if is_main:
                eval_args = (unwrap(model), eval_ds, train_ds, cfg, device, dtype, step)
                elog = guarded_eval(_scheduled_eval, *eval_args, pixel_space, run.out_dir)
                if elog is not None:
                    log_eval(elog, step, step + wandb_step_offset, shown=_in_eval_line)

            maybe_barrier()

        if save_steps and step % save_steps == 0:
            if is_main:
                save_step(run, model, optim, step, **saved, gate_on_latest=False)

            maybe_barrier()

    if is_main and not stop[0]:
        save_latest(run, model, optim, stop_steps, **saved)

    close_run(run, stopped=stop[0])


if __name__ == "__main__":
    main()
