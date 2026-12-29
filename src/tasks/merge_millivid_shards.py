"""Merge sharded ``eval_minecraft_generation`` runs into one result.

The full test set at 2048 frames is long enough that it runs as several shards (``shard_id`` /
``num_shards``). This reduces them to the numbers a single run would have produced: the Frechet
distances are not linear, so per-shard FID / FVD cannot be averaged, but their sufficient statistics are
additive, and summing them across shards before one reduce is exact. Likewise the band means average
over episodes at each frame index before banding, so they need every shard's raw per-frame curves.

Usage:
  bash scripts/minecraft/merge_dit.sh
  python -m src.tasks.merge_millivid_shards out=<dir> shards=<dir1>,<dir2>,<dir3>
  python -m src.tasks.merge_millivid_shards out=<dir> shards=<glob>
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.metrics.bands import BANDS, BandFrechet, aggregate_bands
from src.utils.cli import parse_kv_args

USAGE = "usage: python -m src.tasks.merge_millivid_shards out=<dir> shards=<d1>,<d2>[,...]|<glob>"


def _resolve(spec: str) -> list[Path]:
    """Return the shard directories of a comma-separated list or glob; each must hold ``shard_state.pt``."""
    parts = [p for p in spec.split(",") if p]
    dirs: list[Path] = []
    for p in parts:
        hits = sorted(glob.glob(p))
        dirs += [Path(h) for h in hits] if hits else [Path(p)]
    missing = [d for d in dirs if not (d / "shard_state.pt").is_file()]
    assert not missing, f"no shard_state.pt in: {missing}"
    return dirs


def main() -> None:
    """Merge the shard states and write ``<out>/metrics.json``."""
    args = parse_kv_args(sys.argv[1:], USAGE, required=("out", "shards"))
    dirs = _resolve(args["shards"])
    payloads = [torch.load(d / "shard_state.pt", map_location="cpu", weights_only=False) for d in dirs]

    ids = [p["shard"]["id"] for p in payloads]
    total = {p["shard"]["num_shards"] for p in payloads}
    assert len(total) == 1, f"shards disagree on num_shards: {total}"
    k = total.pop()
    eps = sorted(e for p in payloads for e in p["shard"]["episodes"])
    assert len(eps) == len(set(eps)), "shards overlap: an episode would be counted twice"
    # Passes over different roots reuse the shard ids 0..k-1 (episode_offset keeps their episodes
    # disjoint), so the expected count scales with the passes.
    passes = -(-len(ids) // k)
    if len(ids) != k * passes:
        print(
            f"[merge] WARNING: {len(ids)} of {k * passes} shards present (ids {sorted(ids)}); result is partial"
        )

    # Concatenate the raw per-frame curves, then band once over the pooled episode set.
    psnr_gen = [a for p in payloads for a in p["psnr_latent"]["gen"]]
    psnr_draft = [a for p in payloads for a in p["psnr_latent"]["draft"]]
    lowpass: dict[str, list[np.ndarray]] = {}
    for p in payloads:
        for key, v in p["lowpass16"].items():
            lowpass.setdefault(key, []).extend(v)
    ref: dict[str, dict[str, list[np.ndarray]]] = {}
    for p in payloads:
        for curve, per_metric in p["reference"].items():
            for metric, v in per_metric.items():
                ref.setdefault(curve, {}).setdefault(metric, []).extend(v)

    agg = aggregate_bands(psnr_gen, psnr_draft, lowpass, ref)

    states = [p["frechet"] for p in payloads if p.get("frechet")]
    if states:
        # CPU is enough: this sums stored statistics and reduces once, with no backbone forward.
        curves = tuple(sorted({key.split("|")[0] for key in states[0]}))
        want = {key.split("|")[2] for key in states[0]}
        bf = BandFrechet({"fid": "fid" in want, "fvd": "fvd" in want, "clip_len": 16}, "cpu", curves)
        bf.load_summed(states)
        agg["distribution"] = bf.compute()

    scene_rows = [r for p in payloads for r in p["scene_rows"]]
    fracs = [f for p in payloads for f in p["write_fracs"]]
    out_dir = Path(args["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "episodes": len(psnr_gen),
        "bands": [list(b) for b in BANDS],
        "merged_from": [str(d) for d in dirs],
        "shards_present": sorted(ids),
        "shards_expected": k * passes,
        "write_frac": float(np.mean(fracs)) if fracs else None,
        "convention": (
            "Per-band FID/FVD pool each band's frames across ALL merged episodes, from summed "
            "accumulator state -- exact, not an average of per-shard values. Band means average over "
            "episodes at each frame index before banding, so they too are computed on the pooled set."
        ),
        "aggregate": agg,
        "per_scene": scene_rows,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[merge] {len(dirs)} shards, {len(psnr_gen)} episodes -> {out_dir / 'metrics.json'}\n"
        f"  gen   {agg['psnr_latent']['gen']}\n"
        f"  draft {agg['psnr_latent']['draft']}"
    )
    if "distribution" in agg:
        for curve, per_metric in agg["distribution"].items():
            for metric in ("fid", "fvd"):
                if metric in per_metric:
                    print(f"  {curve:6s} {metric}: {per_metric[metric]}")


if __name__ == "__main__":
    main()
