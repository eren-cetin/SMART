"""Minecraft generation table: FLOPs of every row, measured on the checkpoints the scores come from.

Two passes:

  1. generation: the VAE per frame, SMART as scored (the memory rebuilt from ``[0, s)`` by ``read_draft`` at every
     chunk, ``roller: false`` in the evaluation config) and the three upstream MilliVid baselines;
  2. roller: SMART with the memory carried across chunks (``CoarseRoller``), the table's convention.

Each DiT denoise call is measured at one DDIM step and multiplied by 50 (the forward shape is identical at every
step); the fla GSA recurrence is added analytically per call.

Usage (needs a GPU, from the repo root; ``scripts/flops/minecraft.sh`` wraps it):
  python -m src.flops.mc_rows [generation] [roller] [--data DIR] [--ckpt PATH] [--out DIR]
Outputs: <out>/mc_generation.json, <out>/mc_roller.json. <out> defaults to $FLOPS_OUT, else outputs/pflops.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data/loopcraft/eval/2048x256x256"
# The checkpoint the table's scores come from; its config names the frozen memory.
CKPT = REPO / "checkpoints/minecraft/dit.pt"
RES = Path(os.environ.get("FLOPS_OUT") or REPO / "outputs/pflops")


def main() -> None:
    """Run the requested passes with the shared checkpoint, data root and output folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", choices=["generation", "roller"], default=["generation", "roller"])
    ap.add_argument(
        "--data", type=Path, default=ROOT, help="2048-frame LoopCraft test root (episode 0 is traced)"
    )
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=CKPT,
        help="the Minecraft DiT: a slim file, or <run>/checkpoints/<name>.pt for a training run",
    )
    ap.add_argument("--out", type=Path, default=RES, help="output folder")
    args = ap.parse_args()
    parts, root, res, ckpt = args.parts, args.data.resolve(), args.out, args.ckpt
    res.mkdir(parents=True, exist_ok=True)
    if "generation" in parts:
        import src.flops.minecraft_generation as g

        g.CKPT, g.ROOT, g.OUT = ckpt, root, res / "mc_generation.json"
        g.main()
    if "roller" in parts:
        import src.flops.minecraft_roller as r

        r.CKPT, r.ROOT, r.OUT = ckpt, root, res / "mc_roller.json"
        r.REBUILD = res / "mc_generation.json"
        r.main()


if __name__ == "__main__":
    main()
