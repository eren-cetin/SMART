"""VAE FLOPs per retrieval episode, kept separate from the memory's own FLOPs.

``src/tasks/eval_memory.py`` VAE-encodes the full ``[fwd | turn | bwd]`` clip once and decodes the
prediction once at that same length (ground truth stays in pixels and is never decoded), so the
per-episode VAE cost is ``encode(T) + decode(T)``. Both are measured here with FlopCounterMode on the
first episode of each retrieval set, through the same ``vae_encode`` / ``decode_latents_to_video``
calls the evaluation uses.

Usage (needs a GPU, from the repo root; ``METHOD=vae bash scripts/flops/maze.sh`` wraps it):
  python -m src.flops.vae run=<run_dir | slim checkpoint> data=<retrieval_root>/401x64x64 [data=...] \
      [height=256 width=256] [vae=<checkpoint>] out=outputs/pflops/vae_flops_<dataset>.json

``vae=`` replaces the VAE path of the run config.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

import src.configuration.resolvers  # noqa: F401 - registers the OmegaConf resolvers
from src.configuration.legacy import load_stored_run_cfg
from src.data.camera_geometry import MEMORY_MAZE_CAMERA_PITCH_DEG
from src.model.vae.vae_utils import vae_encode, vae_from_cfg
from src.tasks.reversal_common import PixelReversalDataset
from src.utils.checkpoint import checkpoint_cfg
from src.utils.model_cost import measure_flops
from src.visualization.eval_videos import decode_latents_to_video

DEVICE, DTYPE = "cuda", torch.bfloat16


@torch.no_grad()
def episode_vae_flops(vae_enc, vae_dec, img: torch.Tensor) -> dict:
    """Return the FLOPs of one encode and one decode of a ``(T, 3, H, W)`` clip, as the evaluation runs them."""
    holder: dict = {}

    def _enc():
        holder["lat"] = vae_encode(vae_enc, img[None])

    enc, enc_ops = measure_flops(_enc)
    lat = holder["lat"]
    dec, dec_ops = measure_flops(lambda: decode_latents_to_video(lat, vae_dec))
    assert enc is not None and dec is not None, "FLOP measurement failed"
    return {
        "pixel_frames": int(img.shape[0]),
        "latent_frames": int(lat.shape[1]),
        "latent_shape": list(lat.shape[1:]),
        "encode": int(enc),
        "decode": int(dec),
        "total": int(enc + dec),
        "encode_per_op": enc_ops,
        "decode_per_op": dec_ops,
    }


def main() -> None:
    """Measure the first episode of every ``data=`` set and write the JSON."""
    args = [a.split("=", 1) for a in sys.argv[1:]]
    kv = dict(args)
    roots = [Path(v) for k, v in args if k == "data"]
    assert "run" in kv and roots, __doc__
    run_dir = Path(kv["run"])

    # run= is a training run folder or a slim checkpoint, which carries its run config.
    if run_dir.is_file():
        run_cfg = checkpoint_cfg(run_dir)
    else:
        run_cfg = load_stored_run_cfg(run_dir / ".hydra" / "config.yaml")
    OmegaConf.resolve(run_cfg)
    if "vae" in kv:
        run_cfg.evaluate.vae_path = kv["vae"]
    vae_enc, vae_dec = vae_from_cfg(run_cfg.evaluate)
    assert vae_enc is not None and vae_dec is not None, "run has no VAE (pixel-space model?)"
    h = int(kv.get("height", run_cfg.data.get("height", 64)))
    w = int(kv.get("width", run_cfg.data.get("width", 64)))

    out: dict = {
        "run_dir": str(run_dir),
        "vae": {k: run_cfg.evaluate.get(k) for k in ("kind", "vae_path", "frame_stride", "image_shape")},
        "convention": "per episode: encode(full clip) + decode(full clip); GT is never decoded",
        "by_set": {},
    }
    for root in roots:
        ds = PixelReversalDataset(
            str(root),
            eye_height=float(run_cfg.data.get("eye_height", 0.45)),
            fov_vertical_deg=float(run_cfg.data.get("fov_vertical_deg", 80.0)),
            height=h,
            width=w,
            pitch_deg=float(run_cfg.data.get("camera_pitch_deg", MEMORY_MAZE_CAMERA_PITCH_DEG)),
            max_episodes=1,
        )
        sample = ds[0]
        img = sample["full"]["image"].to(DEVICE, DTYPE)
        r = episode_vae_flops(vae_enc, vae_dec, img)
        r["legs"] = [int(v) for v in sample["legs"]]
        out["by_set"][root.name] = r
        print(
            f"[vae-flops] {root.name}: {r['pixel_frames']} px frames -> {r['latent_frames']} latents | "
            f"encode {r['encode'] / 1e12:.3f} T | decode {r['decode'] / 1e12:.3f} T | total {r['total'] / 1e12:.3f} T",
            flush=True,
        )
        torch.cuda.empty_cache()

    dest = Path(kv.get("out", f"outputs/pflops/vae_flops_{run_dir.name}.json"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"[vae-flops] wrote {dest}")


if __name__ == "__main__":
    main()
