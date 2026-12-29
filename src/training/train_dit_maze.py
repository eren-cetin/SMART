"""Train ``MemoryDiT``, the chunk-causal DiT that refines the frozen slot memory's drafts on Memory Maze.

The pretrained geometry-addressed :class:`SlotMemory` is the long-range memory and produces a draft
of the frames to generate (``coarse`` in the code and the metric keys); the DiT
(``src/model/chunkwise_attn/``) generates the detail. One forward builds the
``[ sink | context | coarse | generation ]`` sequence and v-predicts the generation frames ``[1, T)``
at one noise level per generation chunk, under ``cfg.train.noise_schedule`` (``rectified_flow`` or
``cosine_vp``, see :mod:`src.diffusion.noise_schedule`); the loss is the MSE over generation tokens.

The memory is frozen by default (``cfg.train.freeze_memory``); ``freeze_memory=false`` finetunes it as
a low-LR optimizer group scaled by ``ssm_lr_mult``.

Usage:
    python -m src.training.train_dit_maze --config-name maze/dit
"""

from __future__ import annotations

import time
from functools import partial

import hydra
import torch
import wandb
from omegaconf import DictConfig
from torch import Tensor

import src.configuration.resolvers as resolvers  # noqa: F401 -- registers OmegaConf resolvers
from src.data import build_world_dataloaders
from src.data.frames import pix_to_lat
from src.diffusion.noise_schedule import (
    build_noise_schedule,
)
from src.diffusion.timesteps import sample_chunk_t, sample_t
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit
from src.training.eval_pieces import X0Scores, eval_decoder, map_panel, video_log
from src.training.inputs import dit_inputs, scene_batch
from src.training.noising import add_v_stats, build_noisy_gen, num_chunks
from src.training.runtime.model_checkpoint import maybe_resume
from src.training.runtime.optimizer_prep import build_optimizer
from src.training.runtime.run import (
    Batches,
    LrPlan,
    build_ema,
    close_run,
    guarded_eval,
    log_eval,
    master_dtype,
    open_run,
    place_model,
    reduce_means,
    restores_train_mode,
    resume_stream_seed,
    save_latest,
    save_step,
    scheduled_eval,
    sigterm_flag,
    tag_no_weight_decay,
    wrap_ddp,
)
from src.training.runtime.wandb import build_wandb
from src.utils.ddp import is_dist, maybe_barrier, unwrap
from src.visualization.eval_videos import conf_to_video, gt_pred_diff_videos


def _x0_at(model, latents, c2w_norm, K, chunk_n: int, schedule, gen, dtype, cond: dict, t: Tensor) -> Tensor:
    """Return the ``x0`` the draft-conditioned DiT implies from one forward at the levels ``t``.

    As :func:`~src.training.eval_pieces.rf_x0`, with the draft in ``cond`` and the run's
    schedule owning the reparameterization.
    """
    noisy, _v_target, t_frame = build_noisy_gen(latents, t, chunk_n, schedule, generator=gen)
    with torch.autocast("cuda", dtype=dtype):
        v_pred = model(latents, c2w_norm, K, noisy.to(dtype), t, **cond)

    return schedule.to_x0(noisy.float(), v_pred.float(), t_frame)


def _conf_diagnostics(
    coarse: Tensor, conf: Tensor, x0_pred: Tensor, gt_q: Tensor
) -> tuple[float, float, dict]:
    """Return how the draft's and the DiT's errors follow the memory's confidence in one scene.

    Errors are per latent cell, averaged over channels, as in the memory's confidence loss. They tell
    whether the DiT repairs the draft regions the memory is unsure of.

    Returns:
        ``(corr_co, corr_x0, terc)``: the correlation of the log confidence with the log error of the draft
        and of the DiT's ``x0`` (the second should sit closer to 0), and per confidence tercile
        ``{"lo" | "mid" | "hi": (x0 error sum, cells)}`` (the lo tercile is where confidence conditioning
        matters most).
    """
    err_co = (coarse[:, 1:].float() - gt_q).pow(2).mean(dim=2).flatten()
    err_x0 = (x0_pred - gt_q).pow(2).mean(dim=2).flatten()
    c_log = conf[:, 1:].float().flatten().log()
    corr_co = float(torch.corrcoef(torch.stack([c_log, err_co.clamp_min(1e-8).log()]))[0, 1])
    corr_x0 = float(torch.corrcoef(torch.stack([c_log, err_x0.clamp_min(1e-8).log()]))[0, 1])
    q = torch.quantile(c_log, torch.tensor([1 / 3, 2 / 3], device=c_log.device))
    masks = (("lo", c_log < q[0]), ("mid", (c_log >= q[0]) & (c_log < q[1])), ("hi", c_log >= q[1]))
    terc = {k: (float(err_x0[msk].sum()), int(msk.sum())) for k, msk in masks}

    return corr_co, corr_x0, terc


def _rollout_panels(
    model, cfg, sample: dict, latents, c2w_norm, K, conf, schedule, seed: int, dtype
) -> tuple[dict, dict]:
    """Roll one scene out teacher-forced and autoregressively, and decode the panels.

    Args:
        model: The (unwrapped) :class:`MemoryDiT`.
        cfg: Hydra config (reads ``cfg.evaluate.*`` and ``cfg.train.t_sampling.wan_shift``).
        sample: The scene's dataset sample, for the map panel.
        latents: ``(1, T, C, H, W)`` clean latents.
        c2w_norm: The scene's rebased cameras.
        K: Its intrinsics.
        conf: The memory's confidence over the GT history, or None without a head.
        schedule: The run's noise schedule.
        seed: Seed of both rollouts.
        dtype: Compute dtype.

    Returns:
        ``(scalars, decoded)``: ``psnr_{tf,ar}`` and ``psnr_coarse_{tf,ar}``, and the uint8 videos
        ``gt`` / ``pred_{tf,ar}`` / ``coarse_{tf,ar}`` / ``conf_{tf,ar}`` / ``map``.
    """
    from src.inference.rollout.ar import ar_generate

    # ar_generate integrates rectified flow in closed form. Under another schedule the rollout would be
    # wrong while every scalar of the eval stayed right, so refuse rather than log it.
    assert schedule.name == "rectified_flow", (
        f"ar_generate only implements rectified flow; noise_schedule={schedule.name!r} needs its own rollout"
    )

    m = unwrap(model)
    N, fpc = m.chunk_n, getattr(m.ssm, "frames_per_chunk", 1)
    T = latents.shape[1]
    vae_dec = eval_decoder(cfg)
    n_steps = int(cfg.evaluate.get("num_denoise_steps", 35))
    wan_shift = float(cfg.train.t_sampling.get("wan_shift", 1.0))

    # Each rollout also returns the draft it was conditioned on (teacher-forced reads the ground-truth
    # history, autoregressive its own generations); conf_ar is the confidence over the own-generation
    # memory, None without a head.
    pred_tf, coarse_tf = ar_generate(
        model,
        latents,
        c2w_norm,
        K,
        num_denoise_steps=n_steps,
        wan_shift=wan_shift,
        seed=seed,
        teacher_force=True,
        return_coarse=True,
    )
    pred_ar, coarse_ar, conf_ar = ar_generate(
        model,
        latents,
        c2w_norm,
        K,
        num_denoise_steps=n_steps,
        wan_shift=wan_shift,
        seed=seed,
        teacher_force=False,
        return_coarse=True,
        return_conf=True,
        # Inference half of model.ctx_noise; 0.0 presents the own generations as a clean history.
        ctx_residual_t=float(cfg.evaluate.get("ctx_residual_t", 0.0)),
    )

    gt_q = latents[:, 1:].float()
    scalars = {
        "psnr_tf": psnr_from_mse(float((pred_tf.float() - gt_q).pow(2).mean())),
        "psnr_ar": psnr_from_mse(float((pred_ar.float() - gt_q).pow(2).mean())),
        # The draft's own quality: psnr_tf / psnr_ar minus these is what the DiT adds.
        "psnr_coarse_tf": psnr_from_mse(float((coarse_tf.float() - gt_q).pow(2).mean())),
        "psnr_coarse_ar": psnr_from_mse(float((coarse_ar.float() - gt_q).pow(2).mean())),
    }

    decoded = {}
    vid_tf = gt_pred_diff_videos(latents, pred_tf.to(dtype), vae_dec, fpc, size=256, chunk_n=N)
    vid_ar = gt_pred_diff_videos(latents, pred_ar.to(dtype), vae_dec, fpc, size=256, chunk_n=N)
    decoded["gt"] = vid_tf["gt"]
    decoded["pred_tf"] = vid_tf["pred"]
    decoded["pred_ar"] = vid_ar["pred"]
    decoded["coarse_tf"] = gt_pred_diff_videos(
        latents, coarse_tf.to(dtype), vae_dec, fpc, size=256, chunk_n=N
    )["pred"]
    decoded["coarse_ar"] = gt_pred_diff_videos(
        latents, coarse_ar.to(dtype), vae_dec, fpc, size=256, chunk_n=N
    )["pred"]

    # Confidence heatmaps on the decoded timeline: conf_tf reads the ground-truth memory (the
    # training-time conditioning), conf_ar the rollout's own-generation memory. Dark = low confidence.
    if conf is not None:
        lat_idx_c = torch.as_tensor(pix_to_lat(vid_tf["gt"].shape[0], T), device=conf.device)
        decoded["conf_tf"] = conf_to_video(conf[0, lat_idx_c])
        if conf_ar is not None:
            conf_ar_full = torch.cat([torch.ones_like(conf_ar[:, :1]), conf_ar], dim=1)
            decoded["conf_ar"] = conf_to_video(conf_ar_full[0, lat_idx_c])

    maze = map_panel(sample, T, vid_tf["gt"].shape[0])
    if maze is not None:
        decoded["map"] = maze

    return scalars, decoded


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
) -> tuple[dict, dict]:
    """Score teacher-forced single-pass chunk denoising, plus multi-step rollout videos.

    Over all scenes: ``mse_x0`` / ``psnr_x0`` of one teacher-forced forward at seeded per-chunk noise
    levels and ``psnr_x0_t{25,50,75}`` at fixed ones (:class:`X0Scores`), plus, when the memory has a
    confidence head, how the draft's and the DiT's errors follow it (:func:`_conf_diagnostics`).

    On the first scene (when ``enable_viz``): the teacher-forced and autoregressive rollouts with their
    scalars and decoded panels (:func:`_rollout_panels`).

    Args:
        model: The (unwrapped) :class:`MemoryDiT`.
        ds: Eval dataset (per-scene indexed).
        cfg: Hydra config (reads ``cfg.evaluate.vae_path`` and the chunk geometry).
        device: Target device.
        dtype: Compute dtype.
        enable_viz: Decode and log the videos of the first scene (scalars always run).
        prefix: Wandb metric prefix (``eval`` or ``eval_train``).
        n_scenes: Cap on scenes scored; ``None`` scores all.

    Returns:
        ``(log, decoded)``: the wandb-ready scalar and video dict, and the raw uint8 videos.
    """
    from src.model.memory.slot.coarse import ssm_coarse_latents

    model.eval()
    m = unwrap(model)
    N = m.chunk_n
    use_conf = bool(getattr(m.ssm, "use_conf_head", False))
    schedule = build_noise_schedule(cfg.train.get("noise_schedule", None))

    n = len(ds) if n_scenes is None else min(len(ds), n_scenes)
    scores = X0Scores()
    corr_co, corr_x0, corr_cnt = 0.0, 0.0, 0
    terc = {k: [0.0, 0] for k in ("lo", "mid", "hi")}  # x0 MSE by per-scene conf tercile
    decoded: dict = {}
    log: dict = {}

    for si in range(n):
        sample = ds[si]
        batch = scene_batch(sample)
        latents, c2w_norm, K = dit_inputs(batch, device, dtype)
        B, T = latents.shape[:2]
        gt_q = latents[:, 1:].float()

        # One draft (and confidence) read per scene, reused by every forward below: bitwise the
        # in-forward read, and it lets the draft and the confidence calibration be scored. conf is read
        # for DiTs without confidence conditioning too; the forward only uses it under conf_cond.
        with torch.autocast("cuda", dtype=dtype):
            cout = getattr(m, "coarse_latents", ssm_coarse_latents)(
                m.ssm, latents, c2w_norm, K, N, return_conf=use_conf
            )

            coarse, conf = cout if use_conf else (cout, None)

        # Seeded per-scene levels and noise, so eval PSNR is comparable across steps.
        gen = torch.Generator(device=device).manual_seed(1_000_000 + si)
        t_gen = sample_t(B, num_chunks(T, N), device, cfg.train.t_sampling, generator=gen)
        cond = {"coarse": coarse, "conf": conf}
        denoise = partial(_x0_at, model, latents, c2w_norm, K, N, schedule, gen, dtype, cond)
        x0_pred, _ = scores.score(denoise, t_gen, gt_q)

        if conf is not None:
            c_co, c_x0, terc_scene = _conf_diagnostics(coarse, conf, x0_pred, gt_q)
            corr_co += c_co
            corr_x0 += c_x0
            corr_cnt += 1
            for k, (err_sum, cells) in terc_scene.items():
                terc[k][0] += err_sum
                terc[k][1] += cells

        if si == 0 and enable_viz:
            scalars, decoded = _rollout_panels(
                model, cfg, sample, latents, c2w_norm, K, conf, schedule, 1_000_000 + si, dtype
            )
            log |= {f"{prefix}/{k}": v for k, v in scalars.items()}

    model.train()
    log |= scores.log(prefix)
    if corr_cnt:
        log[f"{prefix}/conf_err_corr_coarse"] = corr_co / corr_cnt
        log[f"{prefix}/conf_err_corr_x0"] = corr_x0 / corr_cnt
        for k, (s_, c_) in terc.items():
            if c_:
                log[f"{prefix}/psnr_x0_conf_{k}"] = psnr_from_mse(s_ / c_)

    log |= video_log(prefix, decoded)

    return log, decoded


def _maybe_add_ssm_group(optim: torch.optim.Optimizer, model, cfg: DictConfig, is_main: bool) -> None:
    """Add the unfrozen memory params as a low-LR optimizer group.

    No-op when the memory is frozen (``cfg.train.freeze_memory`` true). Otherwise the trainable memory
    params not already in a group go into their own, whose LR is scaled by ``cfg.train.ssm_lr_mult`` so
    the schedule keeps it below the DiT's.
    """
    if bool(cfg.train.get("freeze_memory", True)):
        return

    ssm_lr_mult = float(cfg.train.get("ssm_lr_mult", 0.1))
    base_lr = float(cfg.train.lr)
    seen = {id(p) for g in optim.param_groups for p in g["params"]}
    ssm_params = [
        p
        for n, p in model.named_parameters()
        if n.startswith("ssm.") and p.requires_grad and id(p) not in seen
    ]
    if not ssm_params:
        return

    optim.add_param_group(
        {
            "name": "ssm",
            "params": ssm_params,
            "lr": base_lr * ssm_lr_mult,
            "weight_decay": float(cfg.train.weight_decay),
            "lr_mult": ssm_lr_mult,
        }
    )
    if is_main:
        n_p = sum(p.numel() for p in ssm_params) / 1e6
        print(
            f"[dit_maze] memory finetune: added memory low-LR group ({n_p:.1f}M params, lr_mult={ssm_lr_mult})"
        )


def _param_counts(model) -> dict[str, int]:
    """Count the parameters of :class:`MemoryDiT`, split by the ``ssm.`` name prefix.

    Returns:
        ``{"total", "ssm", "diffusion", "trainable", "trainable_ssm", "trainable_diffusion"}``: the memory
        against the DiT (everything else), and the ``requires_grad`` share of each (the memory's is 0
        when it is frozen).
    """
    total = ssm = trainable = trainable_ssm = 0
    for name, p in model.named_parameters():
        total += p.numel()
        is_ssm = name.startswith("ssm.")

        if is_ssm:
            ssm += p.numel()

        if p.requires_grad:
            trainable += p.numel()
            if is_ssm:
                trainable_ssm += p.numel()

    return {
        "total": total,
        "ssm": ssm,
        "diffusion": total - ssm,
        "trainable": trainable,
        "trainable_ssm": trainable_ssm,
        "trainable_diffusion": trainable - trainable_ssm,
    }


# Interval sums: plain sums for the per-step scalars, raw sums with their element counts for the
# noise-level bins, so the log block can sum-all_reduce one vector and divide by the counts.
_RUN_KEYS = (
    "loss", "gnorm", "mse_x0", "v_ratio", "v_lo", "n_lo", "v_mid", "n_mid", "v_hi", "n_hi",
    "mse_co", "n_co", "tau", "tau90", "n_tau", "mem_noise", "n",
)  # fmt: skip


def train_step(
    model, batch: dict, schedule, t_sampling_cfg, mem_noise, device, dtype
) -> tuple[torch.Tensor, dict]:
    """Run one chunk-causal v-prediction forward on the memory's draft.

    Args:
        model: The (possibly DDP-wrapped) DiT.
        batch: One training batch.
        schedule: The run's noise schedule.
        t_sampling_cfg: ``cfg.train.t_sampling``.
        mem_noise: ``cfg.train.mem_noise`` when enabled, else None.
        device: This rank's device.
        dtype: The autocast dtype.

    Returns:
        ``(loss, tensors)``: the target MSE over the generation frames, and what the step statistics
        read (``coarse`` / ``conf`` are None without a precomputed draft; ``mem_noise`` is the share of
        memory frames noised).
    """
    mm = unwrap(model)
    N = mm.chunk_n
    latents, c2w_norm, K = dit_inputs(batch, device, dtype)
    B, T = latents.shape[:2]

    # One level per N-frame generation chunk, from the timestep mixture (i.i.d. when chunk_mixture is off).
    t_gen = sample_chunk_t(B, num_chunks(T, N), device, t_sampling_cfg)  # (B, C)
    noisy_gen, v_target, t_frame = build_noisy_gen(latents, t_gen, N, schedule)

    # With a frozen memory the draft (and confidence) is read outside the DDP forward so the step can
    # score it (train/psnr_coarse, tau stats); bitwise the in-forward read. A finetuned memory must run
    # inside the forward so DDP all-reduces its grads.
    coarse = conf = None
    mem_frac = 0.0
    if not mm.finetune_ssm:
        from src.model.memory.slot.coarse import ssm_coarse_latents

        # Frame 0 stays clean (its draft is the ground-truth copy); the DiT's sink / context / targets
        # keep the clean latents: only what the memory writes is corrupted.
        lat_mem = latents
        if mem_noise is not None:
            clip_on = torch.rand(B, device=device) < float(mem_noise.p_clip)
            frame_on = (torch.rand(B, T, device=device) < float(mem_noise.p_frame)) & clip_on[:, None]
            frame_on[:, 0] = False
            t_m = (torch.rand(B, T, device=device) * float(mem_noise.t_max) * frame_on).to(latents.dtype)
            t_b = t_m[..., None, None, None]
            lat_mem = (1.0 - t_b) * latents + t_b * torch.randn_like(latents)
            mem_frac = float(frame_on.float().mean())

        with torch.autocast("cuda", dtype=dtype):
            cout = getattr(mm, "coarse_latents", ssm_coarse_latents)(
                mm.ssm, lat_mem, c2w_norm, K, N, return_conf=mm.conf_cond
            )

        coarse, conf = cout if mm.conf_cond else (cout, None)

    with torch.autocast("cuda", dtype=dtype):
        v_pred = model(latents, c2w_norm, K, noisy_gen.to(dtype), t_gen, coarse=coarse, conf=conf)

        loss = (v_pred.float() - v_target.float()).pow(2).mean()  # (B, T-1, 16, 8, 8) v-MSE

    tensors = {
        "latents": latents,
        "noisy_gen": noisy_gen,
        "v_target": v_target,
        "v_pred": v_pred,
        "t_frame": t_frame,
        "coarse": coarse,
        "conf": conf,
        "mem_noise": mem_frac,
    }

    return loss, tensors


def _add_draft_stats(running: dict, tensors: dict, model) -> None:
    """Add the draft's MSE and, under ``conf_cond``, its trust statistics to the interval sums."""
    coarse, conf = tensors["coarse"], tensors["conf"]
    with torch.no_grad():
        if coarse is not None:
            gt_q = tensors["latents"][:, 1:].float()
            running["mse_co"] += float((coarse[:, 1:].float() - gt_q).pow(2).mean())
            running["n_co"] += 1.0

        if conf is not None:
            tau = model.conf_to_tau(conf[:, 1:])
            running["tau"] += float(tau.mean())
            running["tau90"] += float(torch.quantile(tau.flatten().float(), 0.9))
            running["n_tau"] += 1.0


@hydra.main(version_base=None, config_path="../../configs", config_name="maze/dit")
def main(cfg: DictConfig):
    """Train ``MemoryDiT`` on Wan-VAE-encoded Memory Maze (chunk-causal v-prediction).

    Hydra entry point. DDP-aware (no-op outside torchrun), resume-friendly (SIGTERM saves ``latest.pt``).
    """
    run = open_run(cfg, "dit_maze", rank_seed=True)
    device, dtype, is_main = run.device, run.dtype, run.is_main

    model = build_dit(cfg)

    model = place_model(run, model)
    fp32 = master_dtype(run) == torch.float32
    if fp32 and bool(cfg.train.get("freeze_memory", True)) and hasattr(model, "ssm"):
        # The frozen memory has no optimizer state to protect, so it stays in the compute dtype: the
        # eval rollout (ar_generate) runs ssm_coarse_chunk outside autocast, where fp32 conv
        # weights against bf16 inputs raise.
        model.ssm.to(dtype)
    model.gradient_checkpointing = bool(cfg.train.gradient_checkpointing)

    pc = _param_counts(unwrap(model))
    if is_main:
        print(
            f"world_size={run.world} rank={run.rank} local_rank={run.local_rank} | params (M): "
            f"total={pc['total'] / 1e6:.1f} ssm={pc['ssm'] / 1e6:.1f} "
            f"diffusion={pc['diffusion'] / 1e6:.1f} trainable={pc['trainable'] / 1e6:.1f} "
            f"(ssm={pc['trainable_ssm'] / 1e6:.1f} diffusion={pc['trainable_diffusion'] / 1e6:.1f})"
        )

    # The loader already splits its shards across nodes and workers; no DistributedSampler under DDP.
    train_loader, train_ds, eval_ds = build_world_dataloaders(
        cfg.data, resume_stream_seed(run), int(cfg.train.batch_size)
    )
    eval_ds = train_ds if cfg.data.max_shards is not None else eval_ds
    if is_main:
        print(
            f"streaming train (eval-slice={len(train_ds)}) eval scenes={len(eval_ds)} T={train_ds.num_frames}"
        )

    tag_no_weight_decay(run, model)
    optim = build_optimizer(unwrap(model), cfg, is_main=is_main)
    _maybe_add_ssm_group(optim, unwrap(model), cfg, is_main)

    schedule = build_noise_schedule(cfg.train.get("noise_schedule", None))
    if is_main:
        print(f"[dit_maze] noise schedule: {schedule}")

    max_steps = int(cfg.train.max_steps)

    # checkpoint_paths.init_dit: weights-only DiT init from another run's checkpoint, keeping this run's
    # memory: the donor's ssm.* weights are dropped, and ssm.* must be the only missing keys. Applied
    # before maybe_resume, so a resume from this run's latest.pt still overrides it.
    if init_dit := (cfg.get("checkpoint_paths", None) or {}).get("init_dit", None):
        sd = torch.load(str(init_dit), map_location="cpu")
        missing, unexpected = unwrap(model).load_state_dict(
            {k: v for k, v in sd.items() if not k.startswith("ssm.")}, strict=False
        )
        stray = [k for k in missing if not k.startswith("ssm.")]
        assert not stray and not unexpected, (
            f"init_dit mismatch: missing {stray[:5]} unexpected {unexpected[:5]}"
        )
        if is_main:
            print(
                f"[dit_maze] DiT weights from {init_dit} (its ssm.* dropped, memory stays {cfg.model.memory_ckpt})"
            )

    start_step, resume_run_id, schedule_offset = maybe_resume(cfg, model, optim)
    lr_plan = LrPlan.read(cfg, optim, start_step, schedule_offset)
    wandb_step_offset = schedule_offset  # the wandb axis follows the schedule axis

    # ema_latest.pt is the EMA state (for resume), latest.ema.pt the model-format state dict the eval
    # tasks load. The frozen memory is skipped.
    ema = build_ema(run, model, ignore_prefixes=("ssm.",))
    if is_main:
        lr_plan.announce(run.tag)

    # The frozen memory stays out of the autograd graph, so the trainable DiT graph is static. As in the
    # memory trainer: static_graph only when the memory pools (the pooler / detokenizer adds
    # out-of-order grad-ready edges that desync DDP buckets).
    use_static = is_dist() and getattr(unwrap(model).ssm, "pool_K", None) is not None
    model = wrap_ddp(run, model, find_unused_parameters=False, static_graph=use_static)

    run_id = build_wandb(cfg, unwrap(model), run.out_dir, resume_run_id, is_main)
    if is_main:
        wandb.config.update(
            {
                "params": {
                    "ssm": {"trainable": pc["trainable_ssm"], "total": pc["ssm"]},
                    "diffusion": {"trainable": pc["trainable_diffusion"], "total": pc["diffusion"]},
                    "total": pc["total"],
                }
            },
            allow_val_change=True,
        )

    stop = sigterm_flag()

    save_steps = int(cfg.logger.save_steps)
    t_sampling_cfg = cfg.train.t_sampling
    # train.mem_noise: corrupt what the memory writes for a per-frame subset of some clips, so the
    # confidence head and the draft see degraded memory at train time, as at inference (the store holds
    # the model's own generations). Frozen memory only.
    mn = cfg.train.get("mem_noise", None)
    mem_noise = mn if (mn is not None and bool(mn.get("enabled", False))) else None
    if mem_noise is not None:
        assert not unwrap(model).finetune_ssm, "mem_noise needs the frozen-memory precompute"
        if is_main:
            print(
                f"[dit_maze] mem_noise: p_clip={float(mem_noise.p_clip)} p_frame={float(mem_noise.p_frame)} "
                f"t_max={float(mem_noise.t_max)}"
            )
    model.train()
    batches = Batches(train_loader)
    t_log = time.time()
    running = dict.fromkeys(_RUN_KEYS, 0.0)
    saved = {"run_id": run_id, "schedule_offset": schedule_offset, "ema": ema, "require_finite": False}

    for step in range(start_step, max_steps + 1):
        if stop[0]:
            if is_main:
                print(f"SIGTERM at step {step} -- saving latest (state @ step {step - 1})")
                save_latest(run, model, optim, step - 1, **saved)

            maybe_barrier()
            break

        batch = batches.next()
        lr = lr_plan.set(optim, step)

        loss, tensors = train_step(model, batch, schedule, t_sampling_cfg, mem_noise, device, dtype)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
        optim.step()
        if ema is not None:
            ema.update()

        running["loss"] += float(loss.detach())
        running["gnorm"] += float(gnorm)
        running["n"] += 1
        running["mem_noise"] += tensors["mem_noise"]
        add_v_stats(running, tensors, schedule)
        _add_draft_stats(running, tensors, unwrap(model))

        if step % int(cfg.logger.log_interval) == 0:
            dt = time.time() - t_log
            keys = (
                "loss", "gnorm", "mse_x0", "v_ratio", "v_lo", "v_mid", "v_hi",
                "mse_co", "tau", "tau90", "mem_noise",
            )  # fmt: skip
            cnts = ("n", "n", "n", "n", "n_lo", "n_mid", "n_hi", "n_co", "n_tau", "n_tau", "n")
            vals = reduce_means(running, keys, cnts, device)
            log = {
                "train/loss": vals["loss"],
                "train/grad_norm": vals["gnorm"],
                "train/psnr_x0": psnr_from_mse(max(vals["mse_x0"], 1e-12)),
                "train/loss_t_lo": vals["v_lo"],
                "train/loss_t_mid": vals["v_mid"],
                "train/loss_t_hi": vals["v_hi"],
                "train/v_std_ratio": vals["v_ratio"],
                "train/lr": lr,
                "train/steps_per_sec": int(cfg.logger.log_interval) / max(dt, 1e-6),
                "train/step": step + wandb_step_offset,
            }
            if vals["n_co"] > 0:
                log["train/psnr_coarse"] = psnr_from_mse(max(vals["mse_co"], 1e-12))
                # What the DiT adds over the draft it conditions on (in dB, at the sampled t mix).
                log["train/dit_gain_db"] = log["train/psnr_x0"] - log["train/psnr_coarse"]

            if vals["n_tau"] > 0:
                log["train/tau_mean"] = vals["tau"]
                log["train/tau_p90"] = vals["tau90"]

            if mem_noise is not None:
                # Share of memory frames noised (psnr_coarse then reads the corrupted store).
                log["train/mem_noise_frac"] = vals["mem_noise"]

            if is_main:
                wandb.log(log, step=step + wandb_step_offset)
                gain = f"| gain {log['train/dit_gain_db']:+.2f}dB " if "train/dit_gain_db" in log else ""
                print(
                    f"step {step:6d} | loss {log['train/loss']:.4f} "
                    f"| psnr_x0 {log['train/psnr_x0']:.2f} {gain}"
                    f"| gnorm {log['train/grad_norm']:.2f} | lr {lr:.2e} "
                    f"| {log['train/steps_per_sec']:.2f} it/s"
                )

            running = dict.fromkeys(_RUN_KEYS, 0.0)
            t_log = time.time()

        # Save before the eval, so an eval failure cannot cost the checkpoint.
        if save_steps and step % save_steps == 0:
            if is_main:
                save_step(run, model, optim, step, **saved, gate_on_latest=False)

            maybe_barrier()

        if step % int(cfg.evaluate.every_steps) == 0:
            # Free the cached blocks before and after the eval: its Triton kernels allocate outside
            # PyTorch's pool, and under fp32 master params the step leaves little GPU memory free.
            torch.cuda.empty_cache()
            if is_main:
                eval_args = (evaluate, unwrap(model), eval_ds, train_ds, cfg, device, dtype, step)
                elog = guarded_eval(scheduled_eval, *eval_args)
                torch.cuda.empty_cache()
                if elog is not None:
                    log_eval(elog, step, step + wandb_step_offset)

            maybe_barrier()

    if is_main and not stop[0]:
        save_latest(run, model, optim, max_steps, **saved)

    close_run(run, stopped=stop[0])


if __name__ == "__main__":
    main()
