"""Standalone reconstruction eval of a (finetuned) Wan-VAE, against the stock one.

An absolute reconstruction number only means something next to what the model it replaces scores on the
same frames, so both checkpoints run over the same eval scenes and the per-scene delta is reported. Set
``baseline.vae_path=null`` for a single-model run. Encoding is deterministic (``mu``, no sampling).

Outputs are keyed by step: ``${run_dir}/eval/step_NNNNNN/reconstruction/scene_{k:03d}`` holds
``metrics.json`` (per-model PSNR / SSIM / LPIPS / L1 plus the delta) and the mp4s (gt, recon per model,
diff5x).

Usage:
  bash scripts/maze/eval_vae.sh
  python -m src.inference.eval_vae checkpoint=step_0010000.pt num_eval=4 baseline.vae_path=null
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.data import build_world_dataloaders
from src.data.camera_geometry import MEMORY_MAZE_CAMERA_PITCH_DEG as PITCH_DEG
from src.metrics import MetricSuite
from src.model.vae.trainable import build_trainable_vae, latent_scale, vae_reconstruct
from src.tasks.reversal_common import PixelReversalDataset, flush_scene_videos
from src.visualization.eval_videos import gt_pred_diff_videos


@torch.no_grad()
def reconstruct_scene(vae, frames01, scale) -> torch.Tensor:
    """Encode and decode one scene deterministically; return the reconstruction in ``[0, 1]``."""
    recon, _, _ = vae_reconstruct(vae, frames01, scale, deterministic=True)
    return recon.float().add(1.0).div(2.0).clamp(0.0, 1.0)


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/vae")
def main(cfg: DictConfig) -> None:
    """Score one or two VAE checkpoints on the held-out maze eval split."""
    OmegaConf.resolve(cfg)
    device = str(cfg.device)
    torch.manual_seed(int(cfg.seed))

    run_dir = Path(str(cfg.run_dir))
    ckpt = run_dir / "checkpoints" / str(cfg.checkpoint)
    assert ckpt.is_file(), f"checkpoint not found: {ckpt}"

    # The step (from the sidecar) keys the output folder, so a later checkpoint never overwrites it.
    step = 0
    ts = ckpt.with_name(ckpt.stem + ".train_state.pt")
    if ts.is_file():
        step = int(torch.load(ts, map_location="cpu", weights_only=False).get("step", 0))

    out_dir = run_dir / "eval" / f"step_{step:06d}" / "reconstruction"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Scenes come from the dedicated eval split, except with reversal_root: raw episodes are 1001
    # frames, so only the constructed reversal clips (fwd + turn + bwd) reach the clip lengths the
    # retrieval tasks feed the VAE.
    t_eval = int(cfg.num_frames)
    rev_root = cfg.get("reversal_root", None)
    if rev_root:
        # max_episodes: only num_eval clips are scored, and indexing scans every shard's headers.
        eval_ds = PixelReversalDataset(
            str(rev_root),
            eye_height=0.45,
            fov_vertical_deg=80.0,
            pitch_deg=PITCH_DEG,
            max_episodes=int(cfg.num_eval),
        )
        get_frames = lambda k: eval_ds[k]["full"]["image"][:t_eval]  # noqa: E731
    else:
        _, _, eval_ds = build_world_dataloaders(
            cfg.data, seed=int(cfg.seed), train_batch_size=1, num_eval=int(cfg.num_eval), split="eval"
        )
        get_frames = lambda k: eval_ds[k]["image"][:t_eval]  # noqa: E731

    n_eval = min(int(cfg.num_eval), len(eval_ds))

    def _load(path):
        m = build_trainable_vae(
            OmegaConf.create(
                {"vae_path": str(path), "z_dim": 16, "train_encoder": True, "train_decoder": True}
            )
        )
        return m.to(device).eval().requires_grad_(False)

    models = {"model": _load(ckpt)}
    base_path = cfg.baseline.get("vae_path", None)
    if base_path:
        models["baseline"] = _load(base_path)

    scale = latent_scale(device)
    # One curve per VAE, scored against the raw frames.
    suite = MetricSuite.from_cfg(cfg, device, curves=tuple(models), pixel_space=True)

    print(f"[eval_vae] model   : {ckpt} @ step {step}")
    if base_path:
        print(f"[eval_vae] baseline: {base_path}")

    print(
        f"[eval_vae] {n_eval} scenes x T={t_eval} | src={'reversal' if rev_root else 'eval-split'} -> {out_dir}\n"
    )

    for k in range(n_eval):
        frames = get_frames(k).unsqueeze(0).to(device, torch.float32)
        sdir = out_dir / f"scene_{k:03d}"
        sdir.mkdir(parents=True, exist_ok=True)

        rec, per_model = {}, {}
        for tag, vae in models.items():
            rec[tag] = reconstruct_scene(vae, frames, scale)
            per_model[tag] = suite.update_video(tag, rec[tag][0], frames[0])

        (sdir / "metrics.json").write_text(
            json.dumps(suite.scene_report(f"scene_{k:03d}", per_model), indent=2)
        )
        line = " ".join(
            f"{t}:" + "/".join(f"{np.nanmean(per_model[t][m]):.4f}" for m in ("psnr", "ssim", "lpips"))
            for t in models
            if per_model[t]
        )
        print(f"[eval_vae] scene {k:03d} (p/s/l) {line}")

        if bool(cfg.save_videos):
            # The helper prepends the GT frame 0 to the prediction stream, so frame-0 quality shows in
            # the metrics, not in these videos.
            vids = gt_pred_diff_videos(frames, rec["model"][:, 1:], None, 1, size=256, pixel_space=True)
            saved = {"gt": vids["gt"], "recon": vids["pred"], "diff5x": vids["diff5x"]}
            if "baseline" in rec:
                b = gt_pred_diff_videos(
                    frames, rec["baseline"][:, 1:], None, 1, size=256, pixel_space=True, gt=False, diff=False
                )
                saved["recon_baseline"] = b["pred"]

            n_ok, n_tot = flush_scene_videos(saved, sdir, int(cfg.fps))
            print(f"[eval_vae]   {n_ok}/{n_tot} videos -> {sdir}")

    summary = suite.compute(scenes=n_eval, frames=t_eval, source="reversal" if rev_root else "eval-split")
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[eval_vae] over {n_eval} scenes x T={t_eval}:\n{suite.summary_str()}")

    ref = {t: summary["curves"][t].get("reference", {}).get("mean", {}) for t in models}
    if "baseline" in models and ref["model"] and ref["baseline"]:
        d = {m: ref["model"][m] - ref["baseline"][m] for m in ref["model"]}
        print("[eval_vae] delta (model - baseline): " + "  ".join(f"{m} {v:+.4f}" for m, v in d.items()))

    print(f"[eval_vae] summary -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
