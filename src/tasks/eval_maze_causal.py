"""Memory-retrieval (reverse-recall) eval of the full-history causal DiT (attention only, KV-cached).

The attention-only counterpart of :mod:`src.tasks.eval_maze_generation`, on the same trajectory-reversal episodes.
:class:`~src.model.dit.dit_causal.DiTCausal` has no memory model: its memory is its clean context, so
the forward leg (plus the turn, by default) is prefilled into the clean KV cache and the rest is
generated against it (:func:`~src.inference.rollout.causal_reverse.causal_generate_reverse`), then
scored against GT. ``teacher_forced`` adds a second curve conditioned on the GT past at the price of a
second rollout. The turn, a pivot in place, is prefilled by default; ``turn_in_memory=false`` generates
the turn+backward span that ``eval_memory`` / ``eval_maze_generation`` score. Clips longer than the
trained length run the temporal RoPE in extrapolation.

Outputs land in ``${run_dir}/eval/step_{step:06d}[_ema]/retrieval_causal${out_suffix}``: per-scene mp4s
(``memory_gt`` / ``reverse_gt`` / ``reverse_gen``, mask overlays, top-down maps), a per-scene and an
aggregate ``metrics.json`` (with ``cost`` and ``per_scene`` blocks) and the ``per_frame_psnr.png`` /
``per_frame_image_metrics.png`` curves.

Usage:
  python -m src.tasks.eval_maze_causal run_dir=outputs/eval/baselines/causal_full \
      checkpoint=checkpoints/baselines/causal_full.pt vae_path=checkpoints/maze/vae.pt
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

import src.configuration.resolvers  # noqa: F401 -- registers the topk_from_ratio (+ other) OmegaConf resolvers
from src.inference.eval_setup import camera_pitch, load_checkpoint_sd, load_run_cfg, viz_scenes
from src.inference.rollout.causal_reverse import causal_generate_reverse
from src.metrics import MetricSuite
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit_causal
from src.model.vae.vae_utils import vae_from_cfg
from src.tasks.reversal_common import PixelReversalDataset, mask_videos, save_mp4
from src.utils.model_cost import cost_report, format_cost, measure_flops, peak_vram_gb
from src.visualization.topdown_maze_map import topdown_video

# Camera rig per family: (eye_height, fov_vertical_deg), the defaults of eval_setup.build_eval_stream
# (a causal run has no memory run to read them from). The pitch has no default: it must be set explicitly.
RIG_DEFAULTS = {"maze": (0.45, 80.0), "minecraft": (1.62, 70.0)}


@torch.no_grad()
def _measure_episode_cost(model, sample, roll: dict, n_steps: int) -> dict:
    """Return the params and one episode's FLOPs for the whole AR rollout.

    The measured rollout is discarded and the scored one is generated separately: ops decomposed by
    ``FlopCounterMode`` are not numerically identical to the fused kernels. Pure DiT, so the ATen count is
    complete (no Triton kernel to add analytically).
    """
    out: dict = {}

    def _run() -> None:
        out["r"] = causal_generate_reverse(model, sample["full"], sample["legs"], **roll)

    aten, per_op = measure_flops(_run)
    r = out.get("r", {})
    shape = {
        "latent_frames": int(r.get("n_latent", 0)),
        "memory_frames": int(r.get("lt_mem", 0)),
        "memory_legs": "fwd+turn" if roll.get("turn_in_memory", True) else "fwd",
        "chunk_n": int(model.chunk_n),
        "num_denoise_steps": int(n_steps),
        "use_kv_cache": bool(roll.get("rolling_cache")) or not roll.get("context_window"),
        "context_window": roll.get("context_window") or "all",
        "context_path": (
            ("rolling_cache" if roll.get("rolling_cache") else "compact")
            if roll.get("context_window")
            else "full_cache"
        ),
        "pass": "teacher_forced" if roll.get("teacher_force") else "autoregressive",
    }
    return cost_report(model, aten_flops=aten, shape=shape, per_op=per_op)


def _reversal_set(cfg: DictConfig, run_cfg: DictConfig):
    """Open the raw-pixel reversal set; return ``(ds, n, dataset, eye_height, fov, pitch)``.

    The camera rig comes from the run's own data block; eye height and field of view fall back to the
    family defaults, the pitch must be set (by the run or the task).
    """
    dataset = str(run_cfg.data.get("dataset", "maze"))
    eye_d, fov_d = RIG_DEFAULTS[dataset]
    eye_height = float(run_cfg.data.get("eye_height", eye_d))
    fov = float(run_cfg.data.get("fov_vertical_deg", fov_d))
    pitch = camera_pitch(cfg, run_cfg.data)
    cap = cfg.get("num_eval_scenes", None)
    ds = PixelReversalDataset(
        cfg.data_root,
        eye_height=eye_height,
        fov_vertical_deg=fov,
        height=int(run_cfg.model.latent_h) * 8,  # Wan VAE folds 8x spatially
        width=int(run_cfg.model.latent_w) * 8,
        pitch_deg=pitch,
        # Indexing is a header scan per shard, and only `cap` episodes are scored.
        max_episodes=None if cap is None else int(cap),
    )
    n = min(int(cap), len(ds)) if cap is not None else len(ds)

    return ds, n, dataset, eye_height, fov, pitch


def _acc(ep_scalars: dict, curve: str, latent_psnr: float, m: dict) -> None:
    """Record one episode's latent PSNR and mean image metrics for ``curve``."""
    row = ep_scalars.setdefault(curve, {})
    row.setdefault("latent_psnr", []).append(round(float(latent_psnr), 4))
    for k in ("psnr", "ssim", "lpips"):
        if k in m:
            row.setdefault(k, []).append(round(float(np.nanmean(m[k])), 4))


def _scene_videos(out: dict, out_tf: dict | None, sample: dict, regions, turn_mem: bool, ep_i: int) -> dict:
    """Collect one scene's videos: the legs, the teacher-forced generation, the masks and the maps."""
    decoded = {
        "memory_gt": out["mem_gt"],
        "reverse_gt": out["gen_gt"],
        "reverse_gen": out["gen_pred"],
    }
    if out_tf is not None:
        decoded["reverse_gen_tf"] = out_tf["gen_pred"]

    decoded |= mask_videos(out["gen_mask"], out["gen_pred"], out["gen_gt"], regions)

    # Top-down maps (best-effort), split at the boundary the metrics use. Minecraft agent_pos is
    # (V, 3) with a height column and carries no maze layout.
    try:
        maze = None if sample["maze_layout"] is None else np.asarray(sample["maze_layout"])
        # `gen_pos` holds the turn+bwd poses; legs[1] splits it.
        n_turn = int(sample["legs"][1])
        rev_pos = np.asarray(sample["gen_pos"])[:, :2]
        rev_dir = np.asarray(sample["gen_dir"])
        mem_pos = np.asarray(sample["fwd_pos"])[out["px_trim"] :, :2]
        mem_dir = np.asarray(sample["fwd_dir"])[out["px_trim"] :]
        if turn_mem:  # the turn belongs to the memory panel, not the generated one
            mem_pos = np.concatenate([mem_pos, rev_pos[:n_turn]], 0)
            mem_dir = np.concatenate([mem_dir, rev_dir[:n_turn]], 0)
            rev_pos, rev_dir = rev_pos[n_turn:], rev_dir[n_turn:]

        decoded["memory_map"] = topdown_video(maze, mem_pos, mem_dir, wall_is_zero=True)
        decoded["reverse_map"] = topdown_video(maze, rev_pos, rev_dir, prior_pos=mem_pos, wall_is_zero=True)
    except Exception as e:  # noqa: BLE001 -- topdown map is best-effort, never fatal
        print(f"[retrieval-causal] scene {ep_i:03d}: topdown map skipped: {e}")

    return decoded


def _write_plots(summary: dict, retr_dir: Path, n: int, n_steps: int, with_tf: bool) -> None:
    """Plot the per-frame latent-PSNR curve and the image-metric panels (best-effort)."""

    # The suite already rounded the curves into the payload.
    def _pf(curve: str, family: str, key: str) -> np.ndarray:
        pf = summary["curves"][curve].get(family, {}).get("per_frame", {}).get(key, [])
        return np.array([np.nan if v is None else v for v in pf])

    def _pf_masked(curve: str, region: str, key: str) -> np.ndarray:
        pf = (
            summary["curves"][curve]
            .get("reference", {})
            .get("masked", {})
            .get(region, {})
            .get("per_frame", {})
            .get(key, [])
        )
        return np.array([np.nan if v is None else v for v in pf])

    regions = tuple(summary["curves"]["gen"].get("reference", {}).get("masked", {}))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pf_gen = _pf("gen", "latent", "psnr")
        if not pf_gen.size:
            raise ValueError("latent per-frame curve disabled (metrics.latent / reference.per_frame)")

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(np.arange(len(pf_gen)), pf_gen, marker="o", ms=3, label="gen (AR)")
        if with_tf:
            ax.plot(_pf("gen_tf", "latent", "psnr"), marker="s", ms=3, label="gen_tf (GT history)")

        ax.set_xlabel("generated latent frame index (turn+bwd)")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"causal reverse-recall per-frame PSNR ({n} eps, {n_steps}-step)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(retr_dir / "per_frame_psnr.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval-causal] wrote {retr_dir / 'per_frame_psnr.png'}")

    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval-causal] per-frame plot skipped: {e}")

    # Pixel timeline.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = [("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("lpips", "LPIPS")]
        # A coverage panel joins the grid when visibility regions were scored: a region's curve is
        # unreadable without knowing how much of the frame it covers.
        if regions:
            panels.append(("coverage", "region coverage"))

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        for ax, (key, ylabel) in zip(axes.flat, panels, strict=False):
            if key == "coverage":
                for region in regions:
                    ax.plot(_pf_masked("gen", region, "coverage"), lw=1.2, label=region)
                ax.set_ylim(0, 1)
            else:
                curve = _pf("gen", "reference", key)
                if curve.size:
                    ax.plot(curve, marker="o", ms=3, label="gen (AR)")
                if with_tf:
                    tf_curve = _pf("gen_tf", "reference", key)
                    if tf_curve.size:
                        ax.plot(tf_curve, marker="s", ms=3, label="gen_tf (GT history)")
                # Masked curves as dashed overlays, against the whole-frame number they average into.
                for region in regions if key in ("psnr", "ssim") else ():
                    masked = _pf_masked("gen", region, key)
                    if masked.size:
                        ax.plot(masked, ls="--", lw=1.2, label=f"gen @{region}")

            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)

            ax.set_xlabel("pixel frame index (turn+bwd)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)

        for ax in axes.flat[len(panels) :]:
            ax.set_visible(False)

        fig.suptitle(f"causal reverse-recall per-frame image metrics ({n} eps, {n_steps}-step)")
        fig.tight_layout()
        fig.savefig(retr_dir / "per_frame_image_metrics.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval-causal] wrote {retr_dir / 'per_frame_image_metrics.png'}")

    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval-causal] image-metric plot skipped: {e}")


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/maze_causal")
def main(cfg: DictConfig) -> None:
    """Score a causal DiT checkpoint's reverse-leg generation on a trajectory-reversal set."""
    run_dir, run_cfg = load_run_cfg(cfg)

    arch = str(run_cfg.model.get("arch", None))
    assert arch == "causal", (
        f"eval_maze_causal scores DiTCausal runs only; the run config records model.arch={arch!r} "
        "(use src.tasks.eval_maze_generation for the memory-conditioned DiT)"
    )

    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(int(run_cfg.seed))

    sd, step, step_dir = load_checkpoint_sd(run_dir, cfg.checkpoint)
    model = build_dit_causal(run_cfg).to(device, dtype)
    model.load_state_dict(sd, strict=True)
    model.eval()

    n_steps = int(cfg.get("num_denoise_steps", 35))
    ctx_res = float(cfg.get("ctx_residual_t", 0.0))
    with_tf = bool(cfg.get("teacher_forced", False))
    prefill = int(cfg.get("prefill_frames", 48))
    turn_mem = bool(cfg.get("turn_in_memory", True))
    # Bounded-memory ablation: the clean context capped at this many latent frames (+ the sink).
    ctx_win = cfg.get("context_window", None)
    ctx_win = int(ctx_win) if ctx_win else None
    # Serve the window from a clean KV cache built at the model's own W (the training regime) instead of
    # the compact per-chunk rebuild; only meaningful with a window.
    rolling = bool(cfg.get("rolling_cache", False)) and ctx_win is not None
    flush_every = int(cfg.get("flush_every", 25))
    seed = int(cfg.get("seed") or run_cfg.seed)

    # Always set, overriding the saved run config: a stored `window_w` would otherwise silently window
    # a full-history eval.
    model.window_w = ctx_win
    # A mismatch cuts both ways (a windowed model at full history, or the reverse): warn on either.
    _trained_w = run_cfg.model.get("window_w", None) or None
    if _trained_w != ctx_win:
        print(
            f"[retrieval-causal] WARNING: this run was TRAINED with window_w={_trained_w or 'all'} "
            f"but is being evaluated at context_window={ctx_win or 'all'} -- out-of-distribution.",
            flush=True,
        )

    wan_shift = float(run_cfg.train.t_sampling.get("wan_shift", 1.0))
    # eval_dirname keeps an ablation's outputs out of the main eval/ tree.
    retr_dir = (
        run_dir
        / str(cfg.get("eval_dirname", "eval"))
        / step_dir
        / f"retrieval_causal{cfg.get('out_suffix', '')}"
    )

    ds, n, dataset, eye_height, fov, pitch = _reversal_set(cfg, run_cfg)

    fps = int(cfg.get("fps", 8))
    save_videos = cfg.get("save_videos", True)
    # Per-scene files stop after viz_n scenes; the aggregate metrics.json still covers every episode.
    viz_n = viz_scenes(cfg, n)
    # vae_from_cfg, not the bare loaders: a path alone falls back to the stock whitening, the wrong
    # space for finetuned-VAE latents.
    vae_enc, vae_dec = vae_from_cfg(run_cfg.evaluate)

    print(
        f"[retrieval-causal] {run_dir / 'checkpoints' / cfg.checkpoint} @ step {step} | "
        f"chunk_n={model.chunk_n} "
        f"{'W=' + str(ctx_win) + ' latent frames, ' + ('ROLLING cache' if rolling else 'compact path') if ctx_win else 'W=all, KV cache ON'}"
        f" | {n_steps}-step | wan_shift={wan_shift} | "
        f"ctx_residual_t={ctx_res} | tf={'on' if with_tf else 'off'} | prefill={prefill} | "
        f"memory={'fwd+turn' if turn_mem else 'fwd'} generate={'bwd' if turn_mem else 'turn+bwd'} | "
        f"{dataset} eye_height={eye_height} fov={fov} pitch={pitch} | "
        f"{n}/{len(ds)} episodes -> {retr_dir}",
        flush=True,
    )

    curves = ("gen", "gen_tf") if with_tf else ("gen",)
    suite = MetricSuite.from_cfg(cfg, device, curves=curves)
    roll = {
        "n_steps": n_steps,
        "wan_shift": wan_shift,
        "seed": seed,
        "vae_enc": vae_enc,
        "vae_dec": vae_dec,
        "dtype": dtype,
        "device": device,
        "ctx_residual_t": ctx_res,
        "prefill_frames": prefill,
        "turn_in_memory": turn_mem,
        "context_window": ctx_win,
        "rolling_cache": rolling,
    }
    # Per-episode scalars: the image metrics are means of per-frame values (not the suite's pooled-MSE
    # PSNR) and the latent PSNR is pooled within the episode, for spread and paired tests.
    scene_keys: list[str] = []
    ep_scalars: dict[str, dict[str, list[float]]] = {}

    # FLOPs are measured once, on episode 0's real rollout (they scale with the clip length and
    # num_denoise_steps, both recorded in the payload's shape block).
    cost: dict = cost_report(model)
    for ep_i in range(n):
        sample = ds[ep_i]
        if ep_i == 0 and bool(cfg.get("measure_flops", True)):
            cost = _measure_episode_cost(model, sample, {**roll, "teacher_force": False}, n_steps)
            print(f"[retrieval-causal] {format_cost(cost)}", flush=True)

        out = causal_generate_reverse(model, sample["full"], sample["legs"], **roll)
        if ep_i == 0:
            # The resolved clip geometry (front trim, memory / generated split), before a long run.
            n_gen = int(len(out["pf_mse"]))
            print(
                f"[retrieval-causal] geometry: px_trim={out['px_trim']} | {out['n_latent']} latent "
                f"frames = {out['lt_mem']} memory ({'fwd+turn' if turn_mem else 'fwd'}) + "
                f"{n_gen} generated ({'bwd' if turn_mem else 'turn+bwd'}) | "
                f"{-(-n_gen // model.chunk_n)} chunks x {n_steps} steps",
                flush=True,
            )

        psnr = psnr_from_mse(float(np.nanmean(out["pf_mse"])))
        suite.update_latent("gen", out["pf_mse"])
        per_scene = {
            "gen": suite.update_video("gen", out["gen_pred"], out["gen_gt"], mask_codes=out["gen_mask"])
        }
        # Every scored scene, keyed by name: the aggregate needs the spread, and the sets are paired
        # across lengths.
        scene_keys.append(str(sample["scene"]))
        _acc(ep_scalars, "gen", psnr, per_scene["gen"])

        out_tf = psnr_tf = None
        if with_tf:
            out_tf = causal_generate_reverse(
                model, sample["full"], sample["legs"], **roll, teacher_force=True
            )
            psnr_tf = psnr_from_mse(float(np.nanmean(out_tf["pf_mse"])))
            suite.update_latent("gen_tf", out_tf["pf_mse"])
            per_scene["gen_tf"] = suite.update_video(
                "gen_tf", out_tf["gen_pred"], out_tf["gen_gt"], mask_codes=out_tf["gen_mask"]
            )
            _acc(ep_scalars, "gen_tf", psnr_tf, per_scene["gen_tf"])

        n_ok = 0
        if ep_i < viz_n:
            sdir = retr_dir / f"scene_{ep_i:03d}"
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "metrics.json").write_text(
                json.dumps(suite.scene_report(str(sample["scene"]), per_scene), indent=2)
            )

            if save_videos:
                decoded = _scene_videos(out, out_tf, sample, suite.masked_regions, turn_mem, ep_i)
                n_ok = sum(save_mp4(vid, sdir / f"{nm}.mp4", fps) for nm, vid in decoded.items())

        # Durable partial: the aggregate only lands after the last episode.
        if flush_every and (ep_i + 1) % flush_every == 0:
            retr_dir.mkdir(parents=True, exist_ok=True)
            (retr_dir / "per_scene_partial.json").write_text(
                json.dumps({"episodes_done": ep_i + 1, "scenes": scene_keys, **ep_scalars}, indent=2)
            )

        m_gen = per_scene["gen"]
        img_str = (
            ""
            if not m_gen
            else (
                f" | img p/s/l={np.nanmean(m_gen['psnr']):.2f}/{np.nanmean(m_gen['ssim']):.3f}/"
                f"{np.nanmean(m_gen['lpips']):.3f}"
            )
        )
        tf_str = "" if psnr_tf is None else f" tf={psnr_tf:.3f}"
        print(
            f"[retrieval-causal] scene {ep_i:03d} ({sample['scene']}): "
            f"psnr={psnr:.3f}{tf_str}{img_str} | {n_ok} videos",
            flush=True,
        )

    if n == 0:
        return

    retr_dir.mkdir(parents=True, exist_ok=True)
    summary = suite.compute(episodes=n, num_denoise_steps=n_steps)
    summary["cost"] = cost
    summary["peak_vram_gb"] = peak_vram_gb()
    summary["memory_legs"] = "fwd+turn" if turn_mem else "fwd"
    summary["per_scene"] = {"scenes": scene_keys, **ep_scalars}
    (retr_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[retrieval-causal] over {n} episodes ({n_steps}-step):\n{suite.summary_str()}")
    _write_plots(summary, retr_dir, n, n_steps, with_tf)


if __name__ == "__main__":
    main()
