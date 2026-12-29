"""Helpers shared by the trajectory-reversal tasks: the reversal-tar reader, the mp4 writers and the decode."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import imageio.v2 as imageio
import imageio.v3 as imageio_v3
import numpy as np
import torch
import torch.nn.functional as F

from src.data.camera_geometry import (
    MEMORY_MAZE_CAMERA_PITCH_DEG,
    agent_pose_to_c2w,
    build_intrinsics,
)
from src.visualization.eval_videos import decode_latents_to_video

LEGS = ("fwd", "turn", "bwd")
VIZ_SIZE = 256  # mp4 viewing resolution; metrics always score the native decode


def save_mp4(vid: np.ndarray, path: Path, fps: int, size: int | None = VIZ_SIZE) -> bool:
    """Write a ``(T, 3, H, W)`` or ``(T, H, W, 3)`` uint8 video to ``path`` as mp4.

    Upscales to ``size`` for viewing (None writes native). The upscale lives here, not in
    :func:`decode_uint8`, so the metrics score the native frames: SSIM and LPIPS of a bilinear upscale
    report the interpolation, not the model.

    Returns:
        True on success; without an mp4 encoder the frames go to a ``.npy`` and the result is False.
    """
    v = np.asarray(vid)
    if v.ndim == 4 and v.shape[1] == 3:  # (T, 3, H, W) -> (T, H, W, 3)
        v = v.transpose(0, 2, 3, 1)

    v = v.astype(np.uint8)
    if size is not None and v.shape[1] < size:  # (T, H, W, 3): upscale for viewing only
        t = torch.from_numpy(v).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        v = t.clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()

    try:
        imageio.mimwrite(str(path), v, fps=fps, macro_block_size=1)
        return True

    except Exception as e:  # no mp4 encoder: keep the raw frames
        np.save(str(path.with_suffix(".npy")), v)
        print(f"[reversal] mp4 encode failed for {path.name} ({e}); saved {path.stem}.npy instead")
        return False


def flush_scene_videos(decoded: dict, sdir: Path, fps: int) -> tuple[int, int]:
    """Write one scene's decoded videos to ``sdir`` at native size; return ``(n_saved, n_total)``.

    Called inside the scene loop, so a mid-run kill loses at most the scene in flight.
    """
    sdir.mkdir(parents=True, exist_ok=True)
    n_ok = sum(save_mp4(vid, sdir / f"{name}.mp4", fps, size=None) for name, vid in decoded.items())
    return n_ok, len(decoded)


def mask_videos(codes, pred: np.ndarray, gt: np.ndarray, regions=()) -> dict[str, np.ndarray]:
    """Build the visibility-mask inspection videos for one scene.

    Args:
        codes: ``(T, h, w)`` ``seen_mask`` codes of the scored frames, or None (returns ``{}``).
        pred: Decoded ``(T, 3, H, W)`` uint8 prediction.
        gt: Decoded ``(T, 3, H, W)`` uint8 ground truth.
        regions: The scored regions; the overlays are drawn for ``seen`` when present, else the first
            one, so the videos match a number in ``metrics.json``.

    Returns:
        ``reverse_seen_mask`` plus, for the chosen region, ``reverse_gen_<region>`` (the prediction
        darkened outside the region, i.e. what the masked metric scores) and ``reverse_diff_<region>``
        (``5 * abs(gt - pred)``, zeroed outside it).
    """
    if codes is None or not regions:
        return {}

    from src.metrics.masks import region_masks
    from src.visualization.eval_videos import mask_overlay_video, seen_mask_to_video

    size = int(pred.shape[2])
    region = "seen" if "seen" in regions else regions[0]
    keep = region_masks(codes, size, (region,))[region]
    diff = np.abs(gt.astype(np.int16) - pred.astype(np.int16)).clip(0, 51).astype(np.uint8) * 5
    return {
        "reverse_seen_mask": seen_mask_to_video(codes, size),
        f"reverse_gen_{region}": mask_overlay_video(pred, keep),
        f"reverse_diff_{region}": mask_overlay_video(diff, keep, dim=0.0),
    }


def decode_uint8(latents: torch.Tensor, vae_dec, size: int | None = None) -> np.ndarray:
    """Decode ``(1, T, C, H, W)`` to a ``(T, 3, H, W)`` uint8 video at native resolution.

    With ``vae_dec=None`` the frames are already 0-1 RGB and pass straight through. ``size`` resizes
    before quantization; leave it None for anything that feeds metrics (the viewing upscale belongs in
    :func:`save_mp4`).
    """
    v01 = decode_latents_to_video(latents, vae_dec)  # (T, 3, H, W) in [0, 1]
    if size is not None:
        v01 = F.interpolate(v01, size=(size, size), mode="bilinear", align_corners=False)

    return v01.mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()


class PixelReversalDataset:
    """Map-style reader over the raw-pixel trajectory-reversal tars.

    One WebDataset sample is one episode: ``<key>.<leg>.<field>.npy`` for ``leg in {fwd, turn, bwd}`` and
    ``field in {image, agent_pos, agent_dir, depth}``, plus a shared ``<key>.maze_layout.npy``. The
    Minecraft sets store each leg's frames as ``<key>.<leg>.mp4`` and carry no ``maze_layout`` (None).
    The cameras are built from the concatenated ``[fwd | turn | bwd]`` poses in one
    :func:`agent_pose_to_c2w` call, so all legs share one camera frame and reverse poses are comparable
    to the forward poses they revisit.

    Sets built with the data generator's ``render.visibility.enabled`` also carry
    ``<key>.<leg>.seen_mask.npy``, which labels every pixel against what the forward leg saw (codes in
    :mod:`src.metrics.masks`); None otherwise.

    Args:
        data_root: Directory of the ``*.tar`` shards.
        eye_height: Camera height that lifts the agent poses to c2w; must match training.
        fov_vertical_deg: Vertical FoV of the shared intrinsics; must match training.
        height: Frame height.
        width: Frame width.
        pitch_deg: Camera mount pitch; must match training, or the pose address is wrong and the memory
            read silently degrades.
        max_episodes: Stop indexing shards once this many episodes are listed.

    Attributes:
        eye_height: The camera height.
        fov: The vertical FoV in degrees.
        has_seen_mask: Whether the tars carry per-frame ``seen_mask`` labels.
    """

    def __init__(
        self,
        data_root,
        eye_height: float,
        fov_vertical_deg: float,
        height: int = 64,
        width: int = 64,
        pitch_deg: float = MEMORY_MAZE_CAMERA_PITCH_DEG,
        max_episodes: int | None = None,
    ):
        self.eye_height = float(eye_height)
        self.fov = float(fov_vertical_deg)
        self.pitch_deg = float(pitch_deg)
        self.H, self.W = int(height), int(width)
        tars = sorted(Path(data_root).glob("*.tar"))
        if not tars:
            raise FileNotFoundError(f"no *.tar under {data_root}")

        self.index: list[tuple[Path, str]] = []
        self.has_seen_mask = False
        self.mp4_images = False
        self.has_maze = True
        self.has_texture = False
        self.has_meta = False
        for tp in tars:
            with tarfile.open(tp) as tf:
                names = tf.getnames()
                keys = sorted(
                    {n.split(".", 1)[0] for n in names if n.endswith((".fwd.image.npy", ".fwd.mp4"))}
                )
                if keys and not self.index:  # probe the first shard only; the build is homogeneous
                    ns = set(names)
                    self.has_seen_mask = f"{keys[0]}.bwd.seen_mask.npy" in ns
                    self.mp4_images = f"{keys[0]}.fwd.mp4" in ns
                    self.has_maze = f"{keys[0]}.maze_layout.npy" in ns
                    # Figure-only members (maze sets): the per-cell texture assignment and the episode
                    # json whose `textures` block holds its palette.
                    self.has_texture = f"{keys[0]}.cell_texture.npy" in ns
                    self.has_meta = f"{keys[0]}.json" in ns
            self.index += [(tp, k) for k in keys]
            # Indexing is a full header scan per shard, so stop as soon as enough episodes are listed.
            if max_episodes is not None and len(self.index) >= int(max_episodes):
                break

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        tp, key = self.index[idx]

        with tarfile.open(tp) as tf:

            def _load(suffix: str) -> np.ndarray:
                return np.load(io.BytesIO(tf.extractfile(f"{key}.{suffix}").read()))

            def _frames(leg: str) -> np.ndarray:
                if not self.mp4_images:
                    return _load(f"{leg}.image.npy")
                # thread_count=1: pyav sizes its pool from the host's cores and leaks threads per decode.
                return imageio_v3.imread(
                    io.BytesIO(tf.extractfile(f"{key}.{leg}.mp4").read()),
                    index=None,
                    plugin="pyav",
                    thread_count=1,
                )

            imgs = {leg: _frames(leg) for leg in LEGS}
            pos = {leg: _load(f"{leg}.agent_pos.npy") for leg in LEGS}
            head = {leg: _load(f"{leg}.agent_dir.npy") for leg in LEGS}
            maze = _load("maze_layout.npy") if self.has_maze else None
            seen = {leg: _load(f"{leg}.seen_mask.npy") for leg in LEGS} if self.has_seen_mask else None
            tex = _load("cell_texture.npy") if self.has_texture else None
            meta = json.loads(tf.extractfile(f"{key}.json").read()) if self.has_meta else {}

        n_fwd, n_turn, n_rev = (pos[leg].shape[0] for leg in LEGS)
        n_total = n_fwd + n_turn + n_rev
        # The whole [fwd|turn|bwd] clip in one camera frame, rebased to the forward leg's frame 0.
        pos_all = np.concatenate([pos[leg] for leg in LEGS], 0)
        dir_all = np.concatenate([head[leg] for leg in LEGS], 0)
        c2w_all = agent_pose_to_c2w(
            pos_all, dir_all, self.eye_height, pitch_deg=self.pitch_deg
        )  # (n_total, 4, 4)
        K_all = build_intrinsics(n_total, self.H, self.W, self.fov)  # (n_total, 3, 3)
        img_all = np.concatenate([imgs[leg] for leg in LEGS], 0)  # (n_total, H, W, 3)

        def _clip(img: np.ndarray) -> torch.Tensor:  # (T, H, W, 3) uint8 -> (T, 3, H, W) 0-1
            return torch.from_numpy(img.copy()).permute(0, 3, 1, 2).contiguous().float().div_(255.0)

        # On the same time axis as the images, so the tasks' trim and slice arithmetic carries it along.
        seen_all = None
        if seen is not None:
            seen_all = torch.from_numpy(np.concatenate([seen[leg] for leg in LEGS], 0).copy())

        return {
            "full": {"image": _clip(img_all), "c2w": c2w_all, "K": K_all, "seen_mask": seen_all},
            "legs": (n_fwd, n_turn, n_rev),
            "maze_layout": maze,
            "fwd_pos": pos["fwd"],
            "fwd_dir": head["fwd"],
            # The turn+backward poses (the recalled portion), for its top-down map.
            "gen_pos": np.concatenate([pos["turn"], pos["bwd"]], 0),
            "gen_dir": np.concatenate([head["turn"], head["bwd"]], 0),
            # Per-leg poses and the texture palette, for the top-down SVG figure.
            "leg_pose": {leg: {"agent_pos": pos[leg], "agent_dir": head[leg]} for leg in LEGS},
            "cell_texture": tex,
            "meta": meta,
            "scene": key,
        }
