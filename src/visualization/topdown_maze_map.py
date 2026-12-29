"""Top-down renderer for a Memory Maze scene: walls, the agent's path and its heading.

:func:`render_topdown_from_poses` and :func:`topdown_video` draw from the ``maze_layout`` / ``agent_pos`` /
``agent_dir`` arrays that every encoded shard carries.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def _maze_canvas(maze: np.ndarray, size: int, wall_is_zero: bool = False):
    """Build the static maze panel and a world-to-image projector.

    Args:
        maze: ``(Mh, Mw)`` wall grid.
        size: Output pixel side length.
        wall_is_zero: Polarity. Default ``False`` reads
            ``> 0 = wall`` (the raw Memory Maze zips). The retrieval tars store
            ``1 = floor, 0 = wall`` and need ``True``: with the wrong polarity walls and floor
            are swapped, which still looks like a plausible maze.

    Returns:
        ``(base, to_img, cell, arrow_len, dot_r)``: ``base`` is the ``(size, size, 3)``
        uint8 walls/floor canvas; ``to_img`` maps a Memory-Maze ``(x, y)`` cell-unit
        position to image pixels (y flipped so 'up' is up); the scalars size the glyphs.
    """
    Mh, Mw = maze.shape
    M = max(Mh, Mw)
    cell = max(1, size // M)
    grid_px = cell * M
    pad = (size - grid_px) // 2

    def to_img(p: np.ndarray) -> tuple[float, float]:
        ix = pad + (p[0] / M) * grid_px
        iy = pad + ((M - p[1]) / M) * grid_px
        return float(ix), float(iy)

    base = np.full((size, size, 3), 210, dtype=np.uint8)
    is_wall = (maze == 0) if wall_is_zero else (maze > 0)
    for i in range(Mh):
        for j in range(Mw):
            if is_wall[i, j]:
                row = Mh - 1 - i  # mirror to match the y-flip in to_img
                base[pad + row * cell : pad + (row + 1) * cell, pad + j * cell : pad + (j + 1) * cell] = (
                    50,
                    50,
                    50,
                )
    return base, to_img, cell, max(2.0, cell * 1.2), max(1, cell // 2)


def render_topdown_from_poses(
    maze_layout: np.ndarray,
    agent_pos: np.ndarray,
    agent_dir: np.ndarray,
    T_latent: int,
    temporal_stride: int | None = None,
    size: int = 64,
) -> np.ndarray:
    """Render a top-down video from the pose arrays a sample carries (no raw zip).

    Frame ``i`` shows the pixel-rate pose ``agent_pos[stride * i]`` (the latent's causal owner), so the
    panel plays in sync with the decoded latent videos.

    Args:
        maze_layout: ``(Mh, Mw)`` wall grid, or ``(T, Mh, Mw)`` (constant per episode; the first is used).
        agent_pos: ``(V, 2)`` agent xy in maze cells, at the pixel rate.
        agent_dir: ``(V, 2)`` agent unit heading, at the pixel rate.
        T_latent: Number of output frames (latent or pixel frame count).
        temporal_stride: Pixel-to-output factor; ``None`` derives ``(V - 1) // (T_latent - 1)``.
        size: Output side length in pixels.

    Returns:
        ``(T_latent, 3, size, size)`` uint8 video.
    """
    pos = np.asarray(agent_pos)
    fwd = np.asarray(agent_dir)
    V = pos.shape[0]
    if temporal_stride is None:
        temporal_stride = max(1, (V - 1) // (T_latent - 1)) if T_latent > 1 else 1

    maze = np.asarray(maze_layout)
    if maze.ndim == 3:
        maze = maze[0]  # constant within an episode

    base, to_img, _, arrow_len, dot_r = _maze_canvas(maze, size)
    raw_idxs = [min(temporal_stride * i, V - 1) for i in range(T_latent)]
    frames = np.empty((T_latent, size, size, 3), dtype=np.uint8)
    # Project the path once, each frame draws a prefix of it.
    path = [to_img(p) for p in pos[: raw_idxs[-1] + 1]]

    for t, ri in enumerate(raw_idxs):
        img = Image.fromarray(base.copy())
        draw = ImageDraw.Draw(img)
        if ri > 0:  # trajectory from the start to the current pixel frame
            draw.line(path[: ri + 1], fill=(80, 120, 220), width=1)

        cx, cy = to_img(pos[ri])
        f = fwd[ri]  # heading; y flipped in to_img, so subtract for the screen line
        draw.line([(cx, cy), (cx + f[0] * arrow_len, cy - f[1] * arrow_len)], fill=(220, 30, 30), width=1)
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(255, 220, 30), outline=(0, 0, 0))
        frames[t] = np.array(img)

    return frames.transpose(0, 3, 1, 2)


def _blank_canvas(pts: np.ndarray, size: int):
    """Build a wall-free canvas and a projector that fits ``pts`` (``(M, 2)`` world xy) into it.

    Same aspect and y-up flip as :func:`_maze_canvas`, for trajectories with no maze layout.

    Returns:
        ``(base, to_img, arrow_len, dot_r)``, the tail of what :func:`_maze_canvas` returns.
    """
    lo, hi = pts.min(0), pts.max(0)
    span = float(np.maximum(hi - lo, 1e-6).max())  # single scale keeps aspect square
    cx, cy = (lo + hi) / 2.0
    pad = size * 0.08
    scale = (size - 2 * pad) / span

    def to_img(p: np.ndarray) -> tuple[float, float]:
        ix = size / 2.0 + (p[0] - cx) * scale
        iy = size / 2.0 - (p[1] - cy) * scale  # y flipped so 'up' is up (matches _maze_canvas)
        return float(ix), float(iy)

    base = np.full((size, size, 3), 210, dtype=np.uint8)
    return base, to_img, max(2.0, size * 0.06), max(1, size // 32)


def topdown_video(
    maze_layout: np.ndarray | None,
    agent_pos: np.ndarray,
    agent_dir: np.ndarray,
    size: int = 256,
    prior_pos: np.ndarray | None = None,
    highlight_indices_per_frame: list | None = None,
    highlight_colors: list | None = None,
    highlight_pos: np.ndarray | None = None,
    highlight_dir: np.ndarray | None = None,
    wall_is_zero: bool = False,
) -> np.ndarray:
    """Render the progressive top-down path of one pixel-rate leg, one map frame per RGB frame.

    Args:
        maze_layout: Wall grid, or ``None`` for a wall-free canvas fitted to the poses.
        agent_pos: ``(T, 2)`` agent xy of the leg.
        agent_dir: ``(T, 2)`` agent unit heading of the leg.
        size: Output side length in pixels.
        prior_pos: An earlier leg (e.g. the forward leg on the reverse map), drawn once as a faded trail.
        highlight_indices_per_frame: ``(T,)`` list; entry ``t`` lists the pose indices to mark on frame
            ``t`` (e.g. retrieved memory frames) with a ring and a heading line. ``None`` and negative
            entries are skipped; the marks sit under the agent glyph.
        highlight_colors: RGB colour per mark slot, indexed modulo its length.
        highlight_pos: Pose array the highlight indices resolve against when they index a longer
            timeline than the leg (default ``agent_pos``).
        highlight_dir: Headings paired with ``highlight_pos`` (default ``agent_dir``).
        wall_is_zero: Maze polarity, as in :func:`_maze_canvas`; ``True`` for the retrieval tars.

    Returns:
        ``(T, 3, size, size)`` uint8 video.
    """
    agent_pos = np.asarray(agent_pos)
    agent_dir = np.asarray(agent_dir)
    hl_pos = agent_pos if highlight_pos is None else np.asarray(highlight_pos)
    hl_dir = agent_dir if highlight_dir is None else np.asarray(highlight_dir)
    if maze_layout is None:
        extra = [np.asarray(p) for p in (prior_pos, highlight_pos) if p is not None]
        fit = np.concatenate([agent_pos, *extra], 0) if extra else agent_pos
        base, to_img, arrow_len, dot_r = _blank_canvas(fit, size)
    else:
        maze = maze_layout if maze_layout.ndim == 2 else maze_layout[0]
        base, to_img, _, arrow_len, dot_r = _maze_canvas(maze, size, wall_is_zero)

    if prior_pos is not None and prior_pos.shape[0] >= 2:
        base_img = Image.fromarray(base.copy())
        ImageDraw.Draw(base_img).line([to_img(p) for p in prior_pos], fill=(150, 175, 210), width=1)
        base = np.array(base_img)

    T = agent_pos.shape[0]
    frames = np.empty((T, size, size, 3), dtype=np.uint8)
    # Project the path once, each frame draws a prefix of it.
    path = [to_img(p) for p in agent_pos]

    for t in range(T):
        img = Image.fromarray(base.copy())
        draw = ImageDraw.Draw(img)

        if t > 0:  # trajectory from this leg's frame 0 to now
            draw.line(path[: t + 1], fill=(80, 120, 220), width=1)

        # Highlight rings and headings, drawn before the agent glyph so the yellow dot stays on top.
        if highlight_indices_per_frame is not None:
            for k, idx in enumerate(highlight_indices_per_frame[t]):
                if idx is None or int(idx) < 0:
                    continue
                j = min(int(idx), hl_pos.shape[0] - 1)
                hx, hy = to_img(hl_pos[j])
                col = highlight_colors[k % len(highlight_colors)] if highlight_colors else (255, 255, 255)
                r = dot_r + 2
                hf = hl_dir[j]  # highlighted camera heading (same y-flip as the agent glyph)
                hlen = arrow_len * 1.8  # longer than the agent's heading line, to tell them apart
                draw.line([(hx, hy), (hx + hf[0] * hlen, hy - hf[1] * hlen)], fill=col, width=2)
                draw.ellipse([hx - r, hy - r, hx + r, hy + r], outline=col, width=2)

        cx, cy = to_img(agent_pos[t])
        f = agent_dir[t]  # heading; y is flipped in to_img so subtract for the screen line
        draw.line([(cx, cy), (cx + f[0] * arrow_len, cy - f[1] * arrow_len)], fill=(220, 30, 30), width=1)
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(255, 220, 30), outline=(0, 0, 0))
        frames[t] = np.array(img)

    return frames.transpose(0, 3, 1, 2)
