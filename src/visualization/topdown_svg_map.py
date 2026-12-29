"""Editable top-down SVG figure for one trajectory-reversal episode.

Thin adapter over ``memorymaze_datagen.visulization.topdown_svg``, which draws the maze
one ``<rect>`` per cell in that cell's own texture colour and overlays a stroked polyline
per leg. It expects an episode dict as :func:`memorymaze_datagen.visulization.episodes.iter_episodes`
yields it; this rebuilds that shape from a :class:`src.tasks.reversal_common.PixelReversalDataset`
sample, so the evaluation gets the same figure without re-reading the shard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_topdown_svg(sample: dict, path: Path, legs=("fwd", "bwd"), **kwargs) -> None:
    """Write the episode's top-down map (maze + trajectories) to ``path`` as SVG.

    Args:
        sample: One ``PixelReversalDataset`` item; needs ``maze_layout`` / ``leg_pose`` and,
            for the texture colours, ``cell_texture`` + ``meta``.
        path: Destination ``.svg`` file.
        legs: Legs to draw, in draw order. The turn is an in-place spin, so the default
            pair is the outward leg and the recalled return.
        **kwargs: Forwarded to ``topdown_svg`` (``cell``, ``line_width``, ``legend``, ...).

    Raises:
        ImportError: If the MemoryMazeDataGen submodule is not on the path.
        KeyError: If the sample carries no ``maze_layout`` (Minecraft reversal sets).
    """
    # Imported here so a missing or uninitialised submodule costs a figure, not the evaluation.
    from memorymaze_datagen.visulization.topdown_svg import topdown_svg

    if sample.get("maze_layout") is None:
        raise KeyError("sample has no maze_layout")

    episode = {
        "key": str(sample["scene"]),
        "maze_layout": np.asarray(sample["maze_layout"]),
        "meta": sample.get("meta") or {},
        **{leg: {k: np.asarray(v) for k, v in p.items()} for leg, p in sample["leg_pose"].items()},
    }
    if sample.get("cell_texture") is not None:
        episode["cell_texture"] = np.asarray(sample["cell_texture"])

    path.write_text(topdown_svg(episode, legs=legs, **kwargs))
