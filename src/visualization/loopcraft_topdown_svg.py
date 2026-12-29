"""Top-down SVG of one LoopCraft test walk, drawn with MinecraftDataGen's ``topdown_svg``.

The MinecraftDataGen renderer expects there-and-back retrieval episodes: ``fwd``/``turn``/``bwd`` legs with a
world-frame ``pose_raw``. The LoopCraft webdataset sets store one continuous walk instead, with ``agent_pos`` =
(x, -z, altitude) and ``agent_dir`` = (-sin yaw, -cos yaw), and no terrain rasters. This adapter loads one sample,
rebuilds ``pose_raw`` = (x, y, z, yaw) in the renderer's world frame, and draws it on the plain-ground fallback.

Scene ``i`` is the i-th sample in shard order, the same index the evaluation tasks use.

    python -m src.visualization.loopcraft_topdown_svg data=<loopcraft_test_root> scene=227 [split=1024] [mark_every=256] [out=...]

``split=N`` draws frames [0, N) as the context (black) and [N, T) as the continuation (red); without it the
walk is one leg. ``mark_every`` drops numbered discs every that many frames along each leg (0 = none).
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "MinecraftDataGen"))
from minecraft_datagen.visualization.topdown_svg import topdown_svg  # noqa: E402


def load_walk(data: Path, scene: int) -> dict:
    """Return ``{key, meta, agent_pos, agent_dir}`` of the ``scene``-th sample in shard order."""
    n = 0
    for shard in sorted(data.glob("shard-*.tar")):
        with tarfile.open(shard) as tf:
            keys = sorted({m.name.split(".", 1)[0] for m in tf.getmembers() if m.isfile()})
            if scene >= n + len(keys):
                n += len(keys)
                continue
            key = keys[scene - n]

            def _read(field: str, _tf=tf, _key=key) -> bytes:
                return _tf.extractfile(f"{_key}.{field}").read()

            return {
                "key": key,
                "meta": json.loads(_read("json")),
                "agent_pos": np.load(io.BytesIO(_read("agent_pos.npy"))),
                "agent_dir": np.load(io.BytesIO(_read("agent_dir.npy"))),
            }
    raise IndexError(f"scene {scene} out of range: {data} holds {n} samples")


def to_pose_raw(agent_pos: np.ndarray, agent_dir: np.ndarray) -> np.ndarray:
    """Return ``(T, 4)`` world (x, y, z, yaw deg): x as stored, y = altitude, z = -column 1, yaw from the heading."""
    yaw = np.degrees(np.arctan2(-agent_dir[:, 0], -agent_dir[:, 1]))
    return np.stack([agent_pos[:, 0], agent_pos[:, 2], -agent_pos[:, 1], yaw], axis=1).astype(np.float64)


def main() -> None:
    """Draw the walk named by the ``key=value`` arguments and write the SVG."""
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    data, scene = Path(args["data"]), int(args["scene"])
    split, mark = int(args.get("split", 0)), int(args.get("mark_every", 256))
    walk = load_walk(data, scene)
    pose = to_pose_raw(walk["agent_pos"], walk["agent_dir"])
    T = len(pose)

    if 0 < split < T:
        # The continuation starts on the context's last pose so the two lines join.
        legs = {"context": pose[:split], "continuation": pose[split - 1 :]}
        labels = {
            "context": f"context, frames 0-{split - 1}",
            "continuation": f"continuation, frames {split}-{T - 1}",
        }
    else:
        legs = {"fwd": pose}
        labels = {"fwd": f"walk, frames 0-{T - 1}"}
    if mark > 0:
        labels = {k: f"{v} (discs every {mark} frames)" for k, v in labels.items()}

    episode = {
        "key": f"scene {scene:03d} = sample {walk['key']} ({walk['meta'].get('source_file', '?')})",
        "meta": {"n_forward": T, "n_turn": 0, "n_return": 0, **walk["meta"]},
        **{leg: {"pose_raw": p} for leg, p in legs.items()},
    }
    samples = {leg: list(range(0, len(p), mark)) for leg, p in legs.items()} if mark > 0 else None
    svg = topdown_svg(episode, legs=tuple(legs), samples=samples, labels=labels)

    out = Path(args.get("out", data / "topdown" / f"scene_{scene:03d}.svg"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg)
    ext = pose[:, [0, 2]].max(0) - pose[:, [0, 2]].min(0)
    print(
        f"[topdown] scene {scene} ({walk['key']}, {T} frames, extent {ext[0]:.1f} x {ext[1]:.1f} blocks) -> {out}"
    )


if __name__ == "__main__":
    main()
