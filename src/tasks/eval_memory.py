"""Memory-retrieval (reverse-recall) eval of a bare memory model, in pixel or latent space.

Asks whether the memory alone (no DiT) can recall an episode's return leg from a store prefilled with
its outward leg, for any memory type (``model.arch``). An episode has three legs, ``fwd`` (outward),
``turn`` (in-place spin) and ``bwd`` (return); the forward leg is written and the turn+backward poses
are read write-free (see :func:`~src.inference.rollout.recall.recall_reverse`). The space follows the
run's ``latent_ch`` (3 = RGB pixels, 16 = VAE latents).

Outputs land in ``${run_dir}/eval/step_{step:06d}/retrieval${out_suffix}``: per-scene mp4s
(``forward_gt`` / ``reverse_gt`` / ``reverse_memory`` and the top-down maps), a per-scene and an aggregate
``metrics.json``, and ``per_frame_psnr.png`` / ``per_frame_image_metrics.png``.

The metrics are the ``metrics`` Hydra group's (``configs/metrics/*.yaml``, default ``full_eval``), under
the single curve ``coarse`` (the memory's read is the draft). Latent and pixel numbers are not
comparable to each other.

Usage:
  python -m src.tasks.eval_memory run_dir=outputs/eval/maze/memory checkpoint=checkpoints/maze/memory.pt \
      vae_path=checkpoints/maze/vae.pt data_root=data/maze/eval/401x64x64 num_eval_scenes=4
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

import src.configuration.resolvers  # noqa: F401 -- registers the topk_from_ratio (+ other) OmegaConf resolvers
from src.data.camera_geometry import rebase_c2w
from src.inference.eval_setup import (
    camera_pitch,
    checkpoint_file,
    checkpoint_step,
    load_run_cfg,
    read_weights,
    viz_scenes,
)
from src.inference.rollout.recall import recall_reverse
from src.metrics import MetricSuite
from src.metrics.psnr import psnr_from_mse
from src.model.memory import build_memory, get_memory_arch
from src.model.vae.vae_utils import vae_encode, vae_from_cfg
from src.tasks.reversal_common import PixelReversalDataset as _PixelReversalDataset
from src.tasks.reversal_common import mask_videos
from src.tasks.reversal_common import save_mp4 as _save_mp4
from src.utils.model_cost import (
    cost_report,
    format_cost,
    measure_flops,
    peak_vram_gb,
    recurrence_flops,
)
from src.visualization.topdown_maze_map import topdown_video
from src.visualization.topdown_svg_map import save_topdown_svg


@torch.no_grad()
def _measure_episode_cost(model, sample, pixel_space, vae_enc, dtype, device, coarse_chunk) -> dict:
    """Return the params and one episode's FLOPs for the read path (write prefill + write-free read).

    Re-runs the split ``recall_reverse`` uses under FlopCounterMode, so the count is of the real
    workload. The recurrence is Triton, so it is added analytically (:mod:`src.utils.model_cost`).
    """
    full = sample["full"]
    img = full["image"].to(device, dtype)
    c2w = full["c2w"][None].to(device, torch.float32)
    c2w = rebase_c2w(c2w).to(dtype)
    K = full["K"][None].to(device, dtype)
    n_fwd = int(sample["legs"][0])

    if pixel_space:
        mem = img[:n_fwd][None].contiguous()
        read_frames = torch.arange(n_fwd, img.shape[0], device=device)
    else:
        full_lat = vae_encode(vae_enc, img[None]).to(dtype)
        lt_fwd = n_fwd if full_lat.shape[1] == img.shape[0] else 1 + (n_fwd - 1) // 4
        mem = full_lat[:, :lt_fwd].contiguous()
        read_frames = torch.arange(lt_fwd, full_lat.shape[1], device=device)

    aten, per_op = measure_flops(lambda: coarse_chunk(model, mem, c2w, K, read_frames))
    tpf = int(getattr(model, "pool_K", None) or 1)
    n_w, n_r = int(mem.shape[1]) * tpf, int(read_frames.numel()) * tpf
    # The slot memory's recurrence, counted analytically.
    gsa = None if aten is None else recurrence_flops(model, n_w, n_r)
    shape = {
        "write_frames": int(mem.shape[1]),
        "read_frames": int(read_frames.numel()),
        "tokens_per_frame": tpf,
    }
    return cost_report(model, aten_flops=aten, gsa=gsa, shape=shape, per_op=per_op)


def _load_model(cfg: DictConfig, run_dir: Path, run_cfg: DictConfig, device: str, dtype: torch.dtype):
    """Build the run's bare memory and load its checkpoint; return ``(model, coarse_chunk, ckpt_path)``."""
    model = build_memory(run_cfg.model).to(device, dtype)
    coarse_chunk = get_memory_arch(run_cfg.model).coarse_chunk
    ckpt_path = checkpoint_file(run_dir, cfg.get("checkpoint", "latest.pt"))
    model.load_state_dict(read_weights(ckpt_path), strict=True)
    model.eval()

    return model, coarse_chunk, ckpt_path


def _reversal_set(cfg: DictConfig, run_cfg: DictConfig) -> tuple[_PixelReversalDataset, int, float]:
    """Open the raw-pixel reversal set with the run's camera rig; return ``(ds, n, pitch)``.

    A wrong camera tilt degrades recall instead of failing: the pose is the address.
    """
    pitch = camera_pitch(cfg, run_cfg.data)
    cap = cfg.get("num_eval_scenes", None)
    ds = _PixelReversalDataset(
        cfg.data_root,
        eye_height=float(run_cfg.data.get("eye_height", 0.45)),
        fov_vertical_deg=float(run_cfg.data.get("fov_vertical_deg", 80.0)),
        # The CLI wins, else the run's value. Latent-space runs record no height / width, so 128 px
        # sets must pass them.
        height=int(cfg.get("height", None) or run_cfg.data.get("height", 64)),
        width=int(cfg.get("width", None) or run_cfg.data.get("width", 64)),
        pitch_deg=pitch,
        # Indexing is a header scan per shard, and only `cap` episodes are scored.
        max_episodes=None if cap is None else int(cap),
    )
    n = min(int(cap), len(ds)) if cap is not None else len(ds)

    return ds, n, pitch


def _scene_videos(out: dict, sample: dict, regions, ep_i: int) -> dict[str, np.ndarray]:
    """Collect one scene's videos: the legs, the confidence heatmap, the mask panels and the top-down maps."""
    decoded = {
        "forward_gt": out["fwd_gt"],
        "reverse_gt": out["gen_gt"],
        "reverse_memory": out["gen_pred"],
    }
    if out["conf_vid"] is not None:
        decoded["reverse_conf"] = out["conf_vid"]

    decoded |= mask_videos(out["gen_mask"], out["gen_pred"], out["gen_gt"], regions)

    # Top-down maps (best-effort): the forward leg and the recalled turn+backward portion.
    try:
        maze = np.asarray(sample["maze_layout"])
        decoded["forward_map"] = topdown_video(
            maze,
            np.asarray(sample["fwd_pos"]),
            np.asarray(sample["fwd_dir"]),
            wall_is_zero=True,
        )
        decoded["reverse_map"] = topdown_video(
            maze,
            np.asarray(sample["gen_pos"]),
            np.asarray(sample["gen_dir"]),
            prior_pos=np.asarray(sample["fwd_pos"]),
            wall_is_zero=True,
        )
    except Exception as e:  # noqa: BLE001 -- topdown map is best-effort, never fatal
        print(f"[retrieval-memory] scene {ep_i:03d}: topdown map skipped: {e}")

    return decoded


def _write_plots(summary: dict, conf_acc: list[np.ndarray], out_dir: Path, n: int) -> None:
    """Plot the per-frame latent-PSNR curve and the image-metric panels (best-effort)."""
    # The suite already rounded the curves into the payload.
    coarse = summary["curves"]["coarse"]
    pf_psnr = np.array(
        [np.nan if v is None else v for v in coarse.get("latent", {}).get("per_frame", {}).get("psnr", [])]
    )
    img_pf = {k: np.asarray(v) for k, v in coarse.get("reference", {}).get("per_frame", {}).items()}
    if conf_acc and len({c.shape[0] for c in conf_acc}) == 1:  # per-frame mean confidence curve
        img_pf["conf"] = np.nanmean(np.stack(conf_acc, 0), 0)

    masked_pf = {
        r: {k: np.asarray(v) for k, v in blk.get("per_frame", {}).items()}
        for r, blk in coarse.get("reference", {}).get("masked", {}).items()
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not pf_psnr.size:
            raise ValueError("latent per-frame curve disabled (metrics.latent / reference.per_frame)")

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(np.arange(len(pf_psnr)), pf_psnr, marker="o", ms=3, label="memory reverse-recall")
        ax.set_xlabel("reverse frame index")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"reverse-recall per-frame PSNR ({n} eps)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "per_frame_psnr.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval-memory] wrote {out_dir / 'per_frame_psnr.png'}")

    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval-memory] per-frame plot skipped: {e}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = [
            ("psnr", "PSNR (dB)"),
            ("ssim", "SSIM"),
            ("lpips", "LPIPS"),
            ("conf", "mean confidence"),
        ]
        # A coverage panel joins the grid when visibility regions were scored: a region's curve is
        # unreadable without knowing how much of the frame it covers.
        if masked_pf:
            panels.append(("coverage", "region coverage"))

        ncol = 3 if masked_pf else 2
        fig, axes = plt.subplots(2, ncol, figsize=(5 * ncol, 8))

        for ax, (key, ylabel) in zip(axes.flat, panels, strict=False):
            if key == "coverage":
                for region, pf in masked_pf.items():
                    if "coverage" in pf:
                        ax.plot(pf["coverage"], lw=1.2, label=region)
                ax.set_ylim(0, 1)
            else:
                if key in img_pf:
                    ax.plot(img_pf[key], marker="o", ms=3, label="memory")
                # Masked curves as dashed overlays, against the whole-frame number they average into.
                for region in masked_pf if key in ("psnr", "ssim") else ():
                    if key in masked_pf[region]:
                        ax.plot(masked_pf[region][key], ls="--", lw=1.2, label=f"@{region}")

            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)

            ax.set_xlabel("reverse frame index")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)

        for ax in axes.flat[len(panels) :]:
            ax.set_visible(False)

        fig.suptitle(f"reverse-recall per-frame image metrics ({n} eps)")
        fig.tight_layout()
        fig.savefig(out_dir / "per_frame_image_metrics.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval-memory] wrote {out_dir / 'per_frame_image_metrics.png'}")

    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval-memory] image-metric plot skipped: {e}")


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/memory")
def main(cfg: DictConfig) -> None:
    """Score a memory checkpoint's reverse-leg recall on a trajectory-reversal set."""
    run_dir, run_cfg = load_run_cfg(cfg)

    # Pose-scale override: the model divides the c2w translation by cam_trans_scale, so a value below
    # the run's own inflates the poses the address sees. It compensates for an eval set whose pose
    # scale differs from the training set's; unset keeps the run's own.
    if cfg.get("cam_trans_scale", None) is not None:
        run_cfg.model.cam_trans_scale = float(cfg.cam_trans_scale)
        print(f"[retrieval] cam_trans_scale override: {cfg.cam_trans_scale}", flush=True)

    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(int(run_cfg.seed))

    pixel_space = int(run_cfg.model.get("latent_ch", 16)) == 3
    peak = 1.0 if pixel_space else 2.0  # PSNR peak: 0-1 RGB vs ~[-1, 1] Wan latents

    model, coarse_chunk, ckpt_path = _load_model(cfg, run_dir, run_cfg, device, dtype)

    # The checkpoint's step (0 without a sidecar) tags the output folder.
    step, _ = checkpoint_step(ckpt_path)
    retr_dir = run_dir / "eval" / f"step_{step:06d}" / f"retrieval{cfg.get('out_suffix', '')}"
    if cfg.get("out_dir", None):  # an explicit folder wins over the step layout
        retr_dir = Path(str(cfg.out_dir))

    ds, n, pitch = _reversal_set(cfg, run_cfg)

    fps = int(cfg.get("fps", 8))
    save_videos = cfg.get("save_videos", True)
    # Caps the per-scene files only: every episode is still decoded for the image metrics.
    viz_n = viz_scenes(cfg, n)
    # Pixel models pass 0-1 RGB straight through (no encoder or decoder).
    vae_enc, vae_dec = (None, None) if pixel_space else vae_from_cfg(run_cfg.evaluate)
    print(
        f"[retrieval-memory] {ckpt_path} @ step {step} | pixel={pixel_space} | pitch={pitch} | "
        f"{n}/{len(ds)} episodes -> {retr_dir}"
    )

    conf_acc: list[np.ndarray] = []  # per-episode per-frame mean confidence (conf_head models)
    # Every recalled frame is model output, so there are no GT context frames to exclude.
    suite = MetricSuite.from_cfg(cfg, device, curves=("coarse",), pixel_space=pixel_space)

    # FLOPs depend on the clip length: measured once, on the first episode, with its shape recorded.
    cost: dict = cost_report(model)

    for ep_i in range(n):
        sample = ds[ep_i]
        out = recall_reverse(
            model,
            sample["full"],
            sample["legs"],
            pixel_space=pixel_space,
            vae_enc=vae_enc,
            vae_dec=vae_dec,
            dtype=dtype,
            device=device,
            coarse_chunk=coarse_chunk,
        )

        if out["pf_conf"] is not None:
            conf_acc.append(out["pf_conf"])

        if ep_i == 0:
            cost = _measure_episode_cost(model, sample, pixel_space, vae_enc, dtype, device, coarse_chunk)
            print(f"[retrieval-memory] {format_cost(cost)}")

        suite.update_latent("coarse", out["pf_mse"])
        m = suite.update_video("coarse", out["gen_pred"], out["gen_gt"], mask_codes=out["gen_mask"])

        # Per-scene files for the visualized scenes only; the aggregate covers every episode.
        sdir = retr_dir / f"scene_{ep_i:03d}"
        if ep_i < viz_n:
            sdir.mkdir(parents=True, exist_ok=True)
            report = suite.scene_report(str(sample["scene"]), {"coarse": m})
            (sdir / "metrics.json").write_text(json.dumps(report, indent=2))
            # Editable top-down figure (the maze in its texture colours and both paths); it needs no
            # encoder, so it is not gated on save_videos.
            try:
                save_topdown_svg(sample, sdir / "topdown.svg")
            except Exception as e:  # noqa: BLE001 -- svg figure is best-effort, never fatal
                print(f"[retrieval-memory] scene {ep_i:03d}: topdown svg skipped: {e}")

        n_ok = 0
        if save_videos and ep_i < viz_n:
            decoded = _scene_videos(out, sample, suite.masked_regions, ep_i)
            n_ok = sum(_save_mp4(vid, sdir / f"{nm}.mp4", fps) for nm, vid in decoded.items())

        lat = psnr_from_mse(float(np.nanmean(out["pf_mse"])), max_val=peak)
        img_str = (
            ""
            if not m
            else f" | img p/s/l={np.nanmean(m['psnr']):.2f}/{np.nanmean(m['ssim']):.3f}/{np.nanmean(m['lpips']):.3f}"
        )
        print(
            f"[retrieval-memory] scene {ep_i:03d} ({sample['scene']}): psnr={lat:.3f}{img_str} | {n_ok} videos"
        )

    if n == 0:
        return

    out_dir = retr_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = suite.compute(episodes=n)
    summary["cost"] = cost
    summary["peak_vram_gb"] = peak_vram_gb()
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"[retrieval-memory] over {n} episodes:\n{suite.summary_str()}")
    _write_plots(summary, conf_acc, out_dir, n)


if __name__ == "__main__":
    main()
