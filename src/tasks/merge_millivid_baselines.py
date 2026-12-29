"""Merge ``eval_minecraft_baselines`` segments into one result.

Per method: band means of the per-frame PSNR / SSIM / LPIPS averaged over episodes first (the
``reference`` family of ``merge_millivid_shards``), and per-band FID / FVD from summed Frechet statistics.
With ``smart=<merged metrics.json>`` (the output of ``merge_millivid_shards``) the SMART row is added to
the printed table, and the episode sets are compared: the numbers are aligned only when they are
identical.

Usage:
  bash scripts/minecraft/baselines/merge.sh
  python -m src.tasks.merge_millivid_baselines out_dir=outputs/eval/minecraft/millivid \
      smart=outputs/eval/minecraft/dit/merged/metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from src.metrics.bands import BANDS, BandFrechet, band_label, bands_of, episode_mean_bands
from src.tasks.episode_select import load_scene_map, scene_key
from src.utils.cli import parse_kv_args

USAGE = (
    "usage: python -m src.tasks.merge_millivid_baselines out_dir=<dir>[,<dir2>...] [out=<merged dir>] "
    "[smart=<metrics.json>]"
)


def main() -> None:
    """Merge the segments under ``out_dir`` and write ``<out>/metrics.json``."""
    args = parse_kv_args(sys.argv[1:], USAGE, required=("out_dir",))
    # Several passes (roots) merge into one result; their episode_offset keeps the episodes disjoint.
    dirs = [Path(d) for d in args["out_dir"].split(",") if d]
    paths = sorted(p for d in dirs for p in d.glob("shard*of*/seg*.pt"))
    assert paths, f"no segments under {dirs}"
    # One segment in memory at a time: each holds large Frechet covariance sums. The sums are additive,
    # so accumulating them segment by segment is exactly what load_summed over all of them would compute.
    segs: list[dict] = []  # the small parts: episodes, scenes, reference curves, seconds, config
    frechet: dict = {}
    for p in paths:
        s = torch.load(p, map_location="cpu", weights_only=False)
        if not s["episodes"]:
            continue
        for key, stats in s["frechet"].items():
            acc = frechet.setdefault(key, {})
            for name, t in stats.items():
                t = t.to(torch.float64) if t.is_floating_point() else t
                acc[name] = t if name not in acc else acc[name] + t
        del s["frechet"]
        segs.append(s)

    eps = [e for s in segs for e in s["episodes"]]
    assert len(eps) == len(set(eps)), "segments overlap: an episode would be counted twice"
    scenes = [sc for s in segs for sc in s["scenes"]]
    # Official <chunk>/<ep> key per scene, from each segment's own selection config: flat scene ids
    # restart at zero in every root, so only the key identifies an episode across passes.
    keys = [scene_key(sc, load_scene_map(s["config"].get("episode_map"))) for s in segs for sc in s["scenes"]]
    assert len(keys) == len(set(keys)), "the same official episode appears in two passes"
    methods = list(segs[0]["reference"])

    ref = {m: {} for m in methods}
    for s in segs:
        for m in methods:
            for metric, v in s["reference"][m].items():
                ref[m].setdefault(metric, []).extend(v)

    dist_cfg = segs[0]["config"]["metrics"]["distribution"]
    bf = BandFrechet(dist_cfg, "cpu", tuple(methods))
    bf.load_summed([frechet])
    dist = bf.compute()

    per_scene = [
        {
            "episode": e,
            "scene": sc,
            "key": key,
            **{m: {k: bands_of(ref[m][k][i]) for k in ("psnr", "ssim", "lpips")} for m in methods},
        }
        for i, (e, sc, key) in enumerate(zip(eps, scenes, keys))
    ]
    seconds = {m: [t for s in segs for t in s["seconds"][m]] for m in methods}
    summary = {
        "episodes": len(eps),
        "bands": [list(b) for b in BANDS],
        "merged_from": [str(p) for p in paths],
        "convention": (
            "Same as merge_millivid_shards: band means average per-frame values over episodes before banding; "
            "per-band FID/FVD pool each band's frames over all merged episodes from summed accumulator state."
        ),
        "aggregate": {m: {"reference": episode_mean_bands(ref[m]), "distribution": dist[m]} for m in methods},
        "gpu_seconds_per_episode": {
            m: float(sum(t["total"] for t in seconds[m]) / max(1, sum(t["episodes"] for t in seconds[m])))
            for m in methods
        },
        "per_scene": per_scene,
    }

    rows = {m: summary["aggregate"][m] for m in methods}
    if "smart" in args:
        sp = json.loads(Path(args["smart"]).read_text())
        sp_scenes = sorted(r["scene"] for r in sp["per_scene"])
        same = sp_scenes == sorted(scenes)
        summary["smart"] = {"path": args["smart"], "episodes": len(sp_scenes), "same_episodes": same}
        a = sp["aggregate"]
        rows["smart_full"] = {"reference": a["reference"]["gen"], "distribution": a["distribution"]["gen"]}
        print(f"[merge] SMART episodes {len(sp_scenes)}, baselines {len(scenes)}, identical sets: {same}")

    merged = Path(args["out"]) if "out" in args else dirs[0] / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    (merged / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[merge] {len(paths)} segments, {len(eps)} episodes -> {merged / 'metrics.json'}")
    print("band\tmethod\tpsnr\tssim\tlpips\tfid\tfvd")
    for lo, hi in BANDS:
        lab = band_label(lo, hi)
        for name, r in rows.items():
            vals = [r["reference"][k][lab] for k in ("psnr", "ssim", "lpips")]
            vals += [r["distribution"][k][lab] for k in ("fid", "fvd")]
            print(f"{lab}\t{name}\t" + "\t".join("nan" if v is None else f"{v:.3f}" for v in vals))
    print(
        "gpu s/episode\t" + "\t".join(f"{m} {v:.0f}" for m, v in summary["gpu_seconds_per_episode"].items())
    )


if __name__ == "__main__":
    main()
