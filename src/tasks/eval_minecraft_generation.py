"""Score the Minecraft DiT with its slot memory under MilliVid's own evaluation protocol.

Reproduces what ``src/external/millivid/eval_loopcraft.py`` measures, so the numbers sit beside those of
the released MilliVid checkpoints on the same test split. The protocol:

  1. 256 GT context frames, then generation to the end of the episode (768 frames on the 1024-frame
     split, 1792 on the 2048-frame one);
  2. 50 DDIM steps per chunk over the cosine-VP schedule the weights were trained under;
  3. per-frame metrics in the bands of :data:`src.metrics.bands.BANDS`, counted from the first generated
     frame.

"256 frames of context" means the memory is prefilled with the GT latents ``[0, 256)`` and the DiT
window (``num_context_frames``) is the last frames of them; each chunk writes its generations back into
both.

PSNR is reported under two conventions that must not be mixed: the mean of per-frame dB (MilliVid's
``MetricPSNR``, comparable with the MilliVid numbers), in the band tables, and the pooled
``-10 log10(mean MSE)`` of :class:`~src.metrics.suite.MetricSuite`, beside its SSIM / LPIPS / FID / FVD.

Latents are encoded on the fly: the test split exists only as raw mp4.

Usage:
  bash scripts/minecraft/eval_dit.sh
  python -m src.tasks.eval_minecraft_generation run_dir=outputs/eval/minecraft/dit \
      checkpoint=checkpoints/minecraft/dit.pt +memory_ckpt=checkpoints/minecraft/memory.pt num_eval_scenes=8
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch import Tensor

import src.configuration.resolvers  # noqa: F401 -- registers the OmegaConf resolvers
from src.data.camera_geometry import rebase_c2w
from src.data.dataset_minecraft import build_minecraft_dataloaders
from src.diffusion.noise_schedule import build_noise_schedule
from src.inference.eval_setup import checkpoint_file, checkpoint_step, load_run_cfg, read_weights
from src.inference.rollout.millivid import actions_from_onehot, rollout_episode
from src.metrics import MetricSuite
from src.metrics.bands import (
    BANDS,
    BandFrechet,
    aggregate_bands,
    band_label,
    bands_of,
    lowpass_psnr_per_frame,
)
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit
from src.model.memory.frozen import load_frozen_memory as build_frozen_ssm
from src.model.vae.vae_utils import vae_encode, vae_from_cfg
from src.tasks.episode_select import load_keys, load_scene_map, scene_key
from src.visualization.eval_videos import conf_to_video


def _load_models(cfg: DictConfig, run_dir: Path, run_cfg: DictConfig, device: str, dtype: torch.dtype):
    """Build the Minecraft DiT, load its checkpoint and the frozen memory the run config names.

    Returns:
        ``(model, ssm, ckpt_path)``.
    """
    model = build_dit(run_cfg, arch=str(run_cfg.model.get("arch", "minecraft_dit"))).to(device, dtype)
    ckpt_path = checkpoint_file(run_dir, cfg.get("checkpoint", "latest.pt"))
    model.load_state_dict(read_weights(ckpt_path), strict=True)
    model.eval()
    ssm = build_frozen_ssm(run_cfg, device, dtype)

    return model, ssm, ckpt_path


def _shard_block(cfg: DictConfig, n: int) -> tuple[int, int, int, list[int]]:
    """Return ``(num_shards, shard_id, hi_ep, mine)``: this shard's contiguous block of the first ``n`` episodes.

    The eval stream cannot seek, so a shard decodes every episode it passes over: strided shards
    would each decode all of them, contiguous ones stop after their last. The blocks partition ``[0, n)``,
    so the merged metrics equal a single run's.
    """
    num_shards = max(1, int(cfg.get("num_shards", 1)))
    shard_id = int(cfg.get("shard_id", 0))
    assert 0 <= shard_id < num_shards, f"shard_id {shard_id} out of range for {num_shards} shards"
    per = -(-n // num_shards)  # ceil
    lo_ep, hi_ep = shard_id * per, min(n, (shard_id + 1) * per)
    mine = list(range(lo_ep, hi_ep))

    return num_shards, shard_id, hi_ep, mine


def _latent_psnr_per_frame(pred: Tensor, gt_lat: Tensor) -> np.ndarray:
    """Return the per-frame latent PSNR of ``(1, T, C, H, W)`` latents (MilliVid's per-frame convention)."""
    return np.array(
        [psnr_from_mse(float(v)) for v in (pred.float() - gt_lat.float()).pow(2).mean((0, 2, 3, 4))]
    )


def _scene_row(
    sample: dict, pf_gen, pf_draft, lp: dict, m_gen: dict, m_draft: dict, ref_curves: dict
) -> dict:
    """Band one episode's curves and append its decoded-pixel curves to ``ref_curves``.

    Nested as ``{family: {curve: {band: value}}}``: ``psnr_latent`` and ``reference.psnr`` live in
    different spaces (model latent vs decoded pixels), so they stay in separate families.
    """
    row = {
        "scene": str(sample["scene"]),
        "psnr_latent": {"gen": bands_of(pf_gen), "draft": bands_of(pf_draft)},
        "lowpass16": {k: bands_of(v) for k, v in lp.items()},
        "reference": {},
    }
    for curve, m in (("gen", m_gen), ("draft", m_draft)):
        per_metric = {}
        for k, v in m.items():
            arr = np.asarray(v, dtype=float)
            ref_curves[curve].setdefault(k, []).append(arr)
            per_metric[k] = bands_of(arr)
        row["reference"][curve] = per_metric

    return row


def _scene_videos(img: Tensor, first_gen: int, gt_px, pred_px, draft_px, conf: Tensor | None) -> dict:
    """Collect one scene's videos: the GT context, the GT continuation, the generation, the draft, the confidence.

    The context is the conditioning: frames ``[0, first_gen)``, which prefilled the memory and whose last
    W frames are the DiT's opening window.
    """
    ctx_px = (img[:first_gen].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
    vids = {"context": ctx_px, "gt": gt_px, "gen": pred_px, "draft": draft_px}
    if conf is not None:
        vids["conf"] = conf_to_video(conf[0])

    return vids


def _write_partial(
    out_root: Path, ep: int, num_steps: int, first_gen: int, aggregate: dict, scene_rows
) -> None:
    """Write the running band report after every episode.

    metrics.json only lands at the end, so a run cut short still leaves numbers for the episodes it
    finished. No ``distribution`` here: the Frechet state is meant to be reduced once, so it lands in
    metrics.json only.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "bands_partial.json").write_text(
        json.dumps(
            {
                "episodes_done": ep + 1,
                "num_denoise_steps": num_steps,
                "first_denoised_frame": first_gen,
                "bands": [list(b) for b in BANDS],
                "aggregate": aggregate,
                "per_scene": scene_rows,
            },
            indent=2,
        )
    )


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/minecraft_generation")
def main(cfg: DictConfig) -> None:
    """Roll the Minecraft DiT out over the test episodes and score it in MilliVid's bands."""
    # The seed is read below, not written into the run config.
    run_dir, run_cfg = load_run_cfg(cfg, seed=False)
    # Memory swap (+memory_ckpt=<path>): the memory's architecture is read from its own config.
    if cfg.get("memory_ckpt", None) is not None:
        print(f"[millivid] memory swap: {run_cfg.model.memory_ckpt} -> {cfg.memory_ckpt}")
        run_cfg.model.memory_ckpt = str(cfg.memory_ckpt)

    device, dtype = "cuda", torch.bfloat16
    seed = int(cfg.get("seed") or run_cfg.seed)
    torch.manual_seed(seed)

    num_ctx = int(run_cfg.model.num_context_frames)
    num_gen = int(run_cfg.model.num_gen_frames)
    first_gen = int(cfg.first_denoised_frame)
    num_steps = int(cfg.num_denoise_steps)
    ablate = bool(cfg.get("ablate_draft", False))
    freeze_memory = bool(cfg.get("freeze_memory", False))
    write_policy = str(cfg.get("write_policy", "always"))
    novel_tau = float(cfg.get("novel_tau", 0.35))
    draft_guidance = float(cfg.get("draft_guidance", 1.0))

    # Confidence ablation: a constant trust in place of the estimated one (null = off).
    trust_override = None if cfg.get("trust_override", None) is None else float(cfg.trust_override)
    if trust_override is not None:
        print(f"[millivid] trust override: every draft cell's trust = {trust_override:g}")

    gated = write_policy == "novel" and not freeze_memory
    assert first_gen >= num_ctx, f"need at least {num_ctx} context frames before frame {first_gen}"

    schedule = build_noise_schedule(run_cfg.train.get("noise_schedule", None))
    assert schedule.name == "cosine_vp", (
        f"the DDIM sampler here integrates the cosine-VP schedule the MilliVid weights were trained "
        f"under; this run used {schedule.name!r}, so its predictions mean something else"
    )

    model, ssm, ckpt_path = _load_models(cfg, run_dir, run_cfg, device, dtype)

    step, is_ema = checkpoint_step(ckpt_path)
    out_root = (
        Path(cfg.out_dir)
        if cfg.get("out_dir")
        else run_dir
        / "eval"
        / f"step_{step:06d}{'_ema' if is_ema else ''}"
        / (
            f"millivid_protocol_c{first_gen}{'_ablated' if ablate else ''}"
            f"{'_frozenmem' if freeze_memory else ''}{f'_novel{novel_tau:g}' if gated else ''}"
            f"{f'_dg{draft_guidance:g}' if draft_guidance != 1.0 else ''}"
            f"{cfg.get('out_suffix', '')}"
        )
    )

    # The autoencoder that wrote this run's latent space, for the on-the-fly encode and decode.
    vae_enc, vae_dec = vae_from_cfg(cfg.vae)
    assert vae_enc is not None, f"could not load the MilliVid autoencoder from {cfg.vae.vae_path}"

    n_req = int(cfg.num_eval_scenes)
    # The raw test split, one window per episode. `eval_stream` is lazy (split="eval" would hold every
    # episode in RAM): finite, unshuffled and un-resampled, so the order is deterministic and sharding
    # by index is disjoint and complete. Iterate-only.
    _, _, ds = build_minecraft_dataloaders(
        cfg.data, seed=seed, train_batch_size=1, num_eval=n_req, split="eval_stream"
    )
    n = n_req
    num_shards, shard_id, hi_ep, mine = _shard_block(cfg, n)
    mine_set = set(mine)
    # Episode selection, shared with eval_minecraft_baselines (src.tasks.episode_select): official keys,
    # a scene map for a root whose numbering is not arithmetic, and an offset that keeps two passes over
    # different roots disjoint.
    wanted = load_keys(cfg.get("episode_keys"))
    scene_map = load_scene_map(cfg.get("episode_map"))
    offset = int(cfg.get("episode_offset", 0))
    print(
        f"[millivid-protocol] {ckpt_path} @ step {step} | W={num_ctx} G={num_gen} | "
        f"context [0, {first_gen}) -> generate [{first_gen}, T) | {num_steps}-step DDIM | "
        f"{'draft ablated (p_stream null) | ' if ablate else ''}"
        f"mem={'frozen at the GT prefill' if freeze_memory else 'growing (generations written back)'}"
        f"{f' | write_policy=novel (tau > {novel_tau})' if gated else ''} | "
        f"{f'draft_guidance={draft_guidance:g} | ' if draft_guidance != 1.0 else ''}"
        f"{schedule} | {len(mine)}/{n} episodes"
        + (f" (shard {shard_id}/{num_shards})" if num_shards > 1 else "")
        + f" -> {out_root}"
    )

    # Two curves: the model and the draft it conditions on. The autoencoder ceiling is not measured here.
    suite = MetricSuite.from_cfg(cfg, device, curves=("gen", "draft"))
    per_frame_psnr: list[np.ndarray] = []
    per_frame_psnr_draft: list[np.ndarray] = []
    # Layout band (16x16 px pooled): gen vs gt, draft vs gt, and gen vs draft (does the DiT follow it).
    lowpass: dict[str, list[np.ndarray]] = {"gen": [], "draft": [], "gen_vs_draft": []}
    # The suite's decoded-pixel per-frame curves (psnr / ssim / lpips), banded as MilliVid bands them.
    ref_curves: dict[str, dict[str, list[np.ndarray]]] = {"gen": {}, "draft": {}}
    # Per-band FID / FVD, on the same switch as the suite's global pair.
    band_frechet = (
        BandFrechet((cfg.get("metrics", None) or {}).get("distribution", None), device, ("gen", "draft"))
        if suite.want_dist
        else None
    )
    scene_rows: list[dict] = []
    write_fracs: list[float] = []  # share of generated chunks the gate admitted (write_policy=novel)

    # Stream in order and keep only this shard's episodes (the skipped ones are still decoded).
    sel = 0
    for sample in iter(ds):
        # By official key when an index.json is given, else by stream position.
        if wanted is not None and scene_key(str(sample["scene"]), scene_map) not in wanted:
            continue
        e, sel = sel, sel + 1
        if e >= hi_ep:
            break  # nothing further belongs to this shard; stop decoding
        if e not in mine_set:
            continue

        ep = e + offset  # the recorded index and the episode's seed; the block logic stays offset-free

        img = sample["image"].to(device, dtype)  # (T, 3, 256, 256) in 0-1
        total = img.shape[0]
        c2w = sample["extrinsics"][None].to(device, torch.float32)
        c2w = rebase_c2w(c2w)  # frame-0 rebase (idempotent)
        K = sample["intrinsics"][None].to(device, torch.float32)
        actions = actions_from_onehot(sample["action"], device)[None]

        latents = vae_encode(vae_enc, img[None]).to(dtype)  # (1, T, 32, 16, 16), no temporal fold
        assert latents.shape[1] == total, (
            f"the MilliVid autoencoder is per frame, so latents must match the pixel count: "
            f"{latents.shape[1]} vs {total}. Check model/vae frame_stride."
        )

        out = rollout_episode(
            model, ssm, schedule, latents, actions, c2w, K,
            num_ctx, num_gen, first_gen, num_steps, seed + ep, run_cfg.model, dtype,
            ablate_draft=ablate, freeze_memory=freeze_memory,
            write_policy=write_policy, novel_tau=novel_tau, draft_guidance=draft_guidance,
            roller=bool(cfg.get("roller", False)),
            roller_hoist=bool(cfg.get("roller_hoist", True)),
            trust_override=trust_override,
        )  # fmt: skip

        if out["write_frac"] is not None:
            write_fracs.append(out["write_frac"])

        gt_lat = latents[:, first_gen:]
        # MilliVid's convention: per-frame PSNR, then the mean.
        pf_gen = _latent_psnr_per_frame(out["pred"], gt_lat)
        pf_draft = _latent_psnr_per_frame(out["draft"], gt_lat)
        per_frame_psnr.append(pf_gen)
        per_frame_psnr_draft.append(pf_draft)

        # The suite's metrics, on decoded frames (the space MilliVid's own metrics live in).
        gt_px = (img[first_gen:].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        pred_px = _decode(out["pred"], vae_dec)
        draft_px = _decode(out["draft"], vae_dec)
        suite.update_latent(
            "gen", (out["pred"].float() - gt_lat.float()).pow(2).mean((0, 2, 3, 4)).cpu().numpy()
        )
        suite.update_latent(
            "draft", (out["draft"].float() - gt_lat.float()).pow(2).mean((0, 2, 3, 4)).cpu().numpy()
        )
        m_gen = suite.update_video("gen", pred_px, gt_px)
        m_draft = suite.update_video("draft", draft_px, gt_px)
        lp = {
            "gen": lowpass_psnr_per_frame(pred_px, gt_px),
            "draft": lowpass_psnr_per_frame(draft_px, gt_px),
            "gen_vs_draft": lowpass_psnr_per_frame(pred_px, draft_px),
        }
        for k, v in lp.items():
            lowpass[k].append(v)

        if band_frechet is not None:
            band_frechet.update("gen", pred_px, gt_px)
            band_frechet.update("draft", draft_px, gt_px)

        row = _scene_row(sample, pf_gen, pf_draft, lp, m_gen, m_draft, ref_curves)
        scene_rows.append(row)

        sdir = out_root / f"scene_{ep:03d}"
        if bool(cfg.get("save_videos", True)):
            sdir.mkdir(parents=True, exist_ok=True)
            vids = _scene_videos(img, first_gen, gt_px, pred_px, draft_px, out["conf"])
            for nm, vid in vids.items():
                _save(vid, sdir / f"{nm}.mp4", int(cfg.get("fps", 8)))
            scene_json = suite.scene_report(str(sample["scene"]), {"gen": m_gen, "draft": m_draft})
            scene_json["bands"] = {"bands": [list(b) for b in BANDS], **row}
            (sdir / "metrics.json").write_text(json.dumps(scene_json, indent=2))

        aggregate = aggregate_bands(per_frame_psnr, per_frame_psnr_draft, lowpass, ref_curves)
        _write_partial(out_root, ep, num_steps, first_gen, aggregate, scene_rows)

        # A band is None when the rollout is shorter than it.
        lat = row["psnr_latent"]
        bands = " ".join(
            f"{lab}=" + ("n/a" if lat["gen"][lab] is None else f"{lat['gen'][lab]:.2f}")
            for lab in (band_label(lo, hi) for lo, hi in BANDS)
        )
        print(
            f"[millivid-protocol] scene {ep:03d} ({sample['scene']}): "
            f"psnr_per_frame all={lat['gen']['all']:.2f} {bands} | draft all="
            f"{lat['draft']['all']:.2f} | lowpass16 gen/draft/gen_vs_draft 257-768 = "
            + "/".join(f"{row['lowpass16'][k]['257-768'] or float('nan'):.2f}" for k in lp)
            + ("" if out["write_frac"] is None else f" | written {out['write_frac']:.2f}")
        )

    if not scene_rows:  # nothing assigned to this shard, or an empty dataset
        return

    out_root.mkdir(parents=True, exist_ok=True)
    n_done = len(scene_rows)
    pf = np.nanmean(np.stack(per_frame_psnr), axis=0)
    pf_d = np.nanmean(np.stack(per_frame_psnr_draft), axis=0)
    summary = suite.compute(episodes=n_done, num_denoise_steps=num_steps, first_denoised_frame=first_gen)
    summary["millivid_protocol"] = {
        "bands": [list(b) for b in BANDS],
        "freeze_memory": freeze_memory,
        "ablate_draft": ablate,
        "write_policy": write_policy,
        "novel_tau": novel_tau if gated else None,
        # A gate that admits everything or nothing is a no-op.
        "write_frac": float(np.mean(write_fracs)) if write_fracs else None,
        "convention": (
            "psnr_per_frame is the MEAN OF PER-FRAME dB (MilliVid's MetricPSNR, comparable to their "
            "17.50 / 13.16 / 11.09 and the 29.85 autoencoder ceiling). The pooled -10log10(mean MSE) "
            "form lives under curves/*/latent and is NOT the same number."
        ),
        "draft_guidance": draft_guidance,
        "shard": {"id": shard_id, "num_shards": num_shards, "episodes": [int(e) for e in mine]},
        "aggregate": aggregate_bands(per_frame_psnr, per_frame_psnr_draft, lowpass, ref_curves),
        "per_scene": scene_rows,
    }
    if band_frechet is not None:
        # Pooled within each band across episodes (see BandFrechet); the sample counts ride along.
        summary["millivid_protocol"]["aggregate"]["distribution"] = band_frechet.compute()

    (out_root / "metrics.json").write_text(json.dumps(summary, indent=2))
    # What a merge needs to reproduce a single run from several shards: the raw per-frame curves and
    # the additive Frechet statistics. Written for every run, so more shards can be added later.
    payload = {
        "shard": {"id": shard_id, "num_shards": num_shards, "episodes": [int(e) + offset for e in mine]},
        "psnr_latent": {"gen": per_frame_psnr, "draft": per_frame_psnr_draft},
        "lowpass16": lowpass,
        "reference": ref_curves,
        "scene_rows": scene_rows,
        "write_fracs": write_fracs,
        "frechet": None if band_frechet is None else band_frechet.state(),
    }
    torch.save(payload, out_root / "shard_state.pt")
    agg = summary["millivid_protocol"]["aggregate"]
    print(
        f"[millivid-protocol] over {n_done} episodes"
        + (f" (shard {shard_id}/{num_shards})" if num_shards > 1 else "")
        + f":\n  gen   {agg['psnr_latent']['gen']}\n"
        + f"  draft {agg['psnr_latent']['draft']}\n{suite.summary_str()}"
    )
    _plot(out_root, pf, pf_d, n_done, num_steps)


def _decode(lat: Tensor, vae_dec) -> np.ndarray:
    """Decode latents to a ``(T, 3, H, W)`` uint8 video."""
    from src.tasks.reversal_common import decode_uint8

    return decode_uint8(lat, vae_dec)


def _save(vid, path: Path, fps: int) -> None:
    """Write a video as mp4."""
    from src.tasks.reversal_common import save_mp4

    save_mp4(vid, path, fps)


def _plot(out_root: Path, pf: np.ndarray, pf_d: np.ndarray, n: int, num_steps: int) -> None:
    """Plot the per-frame PSNR curves with the band boundaries marked (best-effort)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(np.arange(1, len(pf) + 1), pf, lw=1.2, label="gen (DiT-sharpened)")
        ax.plot(np.arange(1, len(pf_d) + 1), pf_d, lw=1.2, label="draft (memory alone)")
        for _lo, hi in BANDS:
            if hi <= len(pf):  # a band past the rollout would stretch the log axis over empty space
                ax.axvline(hi, color="0.7", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("generated frame index (1 = first generated)")
        ax.set_ylabel("per-frame PSNR (dB)")
        ax.set_title(f"MilliVid protocol, {n} episodes, {num_steps}-step DDIM")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_root / "per_frame_psnr.png", dpi=150)
        plt.close(fig)
        print(f"[millivid-protocol] wrote {out_root / 'per_frame_psnr.png'}")
    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[millivid-protocol] plot skipped: {e}")


if __name__ == "__main__":
    main()
