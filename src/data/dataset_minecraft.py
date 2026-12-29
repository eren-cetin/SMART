"""Streaming loaders for the Minecraft (LoopCraft) shards: raw pixels, encoder windows, latents.

The converter (``mc-convert-teco``) writes ``shard-%06d.tar`` under ``data/loopcraft/{train,test}``,
one sample per episode, with flat members ``<key>.mp4`` (verbatim H.264) or ``<key>.image.npy``
(decoded uint8 frames), plus ``.action.npy`` / ``.agent_pos.npy`` / ``.agent_dir.npy`` / ``.json``.

Same three loader layers as ``dataset_maze``. Minecraft has no depth or maze layout, and ``agent_pos``
is ``(T, 3)`` with a height column; the sample layouts are in the package docstring.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import av
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from .camera_geometry import agent_pose_to_c2w, build_intrinsics
from .webdataset_streaming import (
    InMemoryDataset,
    build_latent_dataloaders,
    build_mode_dataloaders,
    build_pixel_dataloaders,
    episode_key,
    load_webdataset,
    probe_num_frames,
    sanitize_sample,
    shard_urls,
    stack_collate,
    worker_seed,
)

# Rendered vertical FoV: MineRL ships `fov:1.5`, which 1.11.2 expands as value*40+70 -> 130.
MINECRAFT_FOV_DEG = 130.0

# Members the converter writes per episode.
_MC_SUFFIXES = (
    "mp4",
    "image.npy",
    "action.npy",
    "agent_pos.npy",
    "agent_dir.npy",
    "json",
)


def _decode_video(sample: dict) -> np.ndarray:
    """Return an episode's frames as ``(T, H, W, 3)`` uint8, from the ``mp4`` or the ``image.npy`` member.

    ``thread_count=1`` is required: pyav sizes its thread pool from the host core count (not the CPUs
    granted to the process) and leaks threads per decode until ``avcodec_open2`` fails with EAGAIN.
    Single-threaded decoding keeps the thread count flat at a small cost in decode time.
    """
    if "mp4" not in sample:
        return np.load(io.BytesIO(sample["image.npy"]))

    buf = io.BytesIO(sample["mp4"])
    with av.open(buf) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(stream)])

    buf.close()
    return frames


@dataclass
class MinecraftStreamingDatasetCfg:
    """Settings of the raw-pixel Minecraft stream."""

    name: Literal["minecraft_streaming"] = "minecraft_streaming"
    roots: list[Path] = field(default_factory=list)  # dirs of shard-*.tar
    num_views: int = 36
    height: int = 128
    width: int = 128
    eye_height: float = 1.62
    fov_vertical_deg: float = MINECRAFT_FOV_DEG
    shuffle_shards: bool = True
    resampled: bool = True
    shuffle_buffer: int = 100
    split: bool = True  # wds node/worker shard split; False = the full stream on every rank
    # First frame of the num_views window; None = a random start per episode. 0 takes the first
    # num_views frames, e.g. to evaluate a shorter length on a root of longer episodes.
    window_start: int | None = None


class MinecraftStreamingDataset(IterableDataset):
    """Stream raw Minecraft episodes as one ``num_views`` window each (random, or at ``window_start``)."""

    def __init__(self, cfg: MinecraftStreamingDatasetCfg, stage: str = "train", seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.seed = seed
        self.urls = shard_urls(cfg.roots)

    def _decode(self, rng):
        H, W, V = self.cfg.height, self.cfg.width, self.cfg.num_views
        K = build_intrinsics(V, H, W, self.cfg.fov_vertical_deg)

        def decode(sample):
            sample = sanitize_sample(sample, _MC_SUFFIXES)
            img = _decode_video(sample)  # (T,H,W,3) uint8, native res
            pos = np.load(io.BytesIO(sample["agent_pos.npy"]))  # (T,3) x, y, height
            head = np.load(io.BytesIO(sample["agent_dir.npy"]))  # (T,2)
            act = np.load(io.BytesIO(sample["action.npy"]))  # (T,A) one-hot
            T = img.shape[0]

            if self.cfg.window_start is not None:
                start = min(int(self.cfg.window_start), max(T - V, 0))
            else:
                start = int(rng.integers(0, T - V + 1)) if T > V else 0

            sl = slice(start, start + V)

            clip = torch.from_numpy(img[sl].copy())
            clip = clip.permute(0, 3, 1, 2).contiguous().float().div_(255.0)
            if clip.shape[-2:] != (H, W):  # resize native frames to the configured grid
                clip = F.interpolate(clip, size=(H, W), mode="bilinear", align_corners=False)
            c2w = agent_pose_to_c2w(pos[sl], head[sl], eye_height=self.cfg.eye_height)

            return {
                "image": clip,
                "scene_id": 0,
                "intrinsics": K,
                "extrinsics": c2w,
                # The raw dead-reckoned track (x, y, height), for the top-down map.
                "agent_pos": torch.from_numpy(pos[sl].copy().astype(np.float32)),
                "agent_dir": torch.from_numpy(head[sl].copy().astype(np.float32)),
                "action": torch.from_numpy(act[sl].copy().astype(np.float32)),
                "scene": sample["__key__"],
            }

        return decode

    def __iter__(self):
        rng = np.random.default_rng(worker_seed(self.seed))
        yield from load_webdataset(
            self.urls,
            self._decode(rng),
            stage=self.stage,
            shuffle_shards=self.cfg.shuffle_shards,
            shuffle_buffer=self.cfg.shuffle_buffer,
            resampled=self.cfg.resampled,
            split=self.cfg.split,
            base_seed=self.seed,
        )


def minecraft_stream_collate(batch: list[dict]) -> dict:
    """Collate raw-pixel samples; the pose and action tracks are kept when every sample has them."""
    return stack_collate(
        batch,
        required=("image", "scene_id", "intrinsics", "extrinsics", "scene"),
        optional=("agent_pos", "agent_dir", "action"),
    )


def build_minecraft_pixel_dataloaders(
    cfg, seed: int, train_batch_size: int, num_eval: int | None = None, split: str = "train"
) -> tuple[DataLoader | None, InMemoryDataset, InMemoryDataset]:
    """Build the raw-pixel Minecraft train loader and eval set; see :func:`build_pixel_dataloaders`."""
    train_scfg = MinecraftStreamingDatasetCfg(
        roots=[Path(r) for r in cfg.roots],
        num_views=int(cfg.num_views),
        height=int(cfg.get("height", 128)),
        width=int(cfg.get("width", 128)),
        eye_height=float(cfg.get("eye_height", 1.62)),
        fov_vertical_deg=float(cfg.get("fov_vertical_deg", MINECRAFT_FOV_DEG)),
        shuffle_shards=bool(cfg.get("shuffle_shards", True)),
        resampled=bool(cfg.get("resampled", True)),
        shuffle_buffer=int(cfg.get("shuffle_buffer", 100)),
        window_start=None if cfg.get("window_start", None) is None else int(cfg.window_start),
    )
    return build_pixel_dataloaders(
        MinecraftStreamingDataset,
        train_scfg,
        minecraft_stream_collate,
        cfg,
        seed,
        train_batch_size,
        num_eval,
        split,
    )


class MinecraftEncodeStreamingDataset(IterableDataset):
    """Finite, deterministic pass over the raw shards for the offline VAE encoder.

    As :class:`data.dataset_maze.MazeEncodeStreamingDataset`, except that frames are decoded from the
    ``mp4`` and resized to ``cfg.height`` / ``cfg.width`` (the dims the encoder writes to
    ``metadata.json``), the camera is level by default, and windows carry an ``action`` track.
    """

    def __init__(self, cfg, start_stride: int, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.start_stride = max(1, int(start_stride))
        self.seed = seed
        self.H = int(cfg.get("height", 128))
        self.W = int(cfg.get("width", 128))
        self.V = int(cfg.num_views)
        self.eye_height = float(cfg.get("eye_height", 1.62))
        self.fov = float(cfg.get("fov_vertical_deg", MINECRAFT_FOV_DEG))
        self.pitch_deg = float(cfg.get("camera_pitch_deg", 0.0))
        _fh = cfg.get("fov_horizontal_deg", None)
        self.fov_h = None if _fh is None else float(_fh)
        self.urls = shard_urls(cfg.roots)

    def _decode_full(self):
        """Return the whole episode; the windows are cut in ``__iter__``."""

        def decode(sample):
            sample = sanitize_sample(sample, _MC_SUFFIXES)
            return {
                "image": _decode_video(sample),  # (T,H,W,3) uint8, native res
                "pos": np.load(io.BytesIO(sample["agent_pos.npy"])),  # (T,3) x, y, height
                "head": np.load(io.BytesIO(sample["agent_dir.npy"])),  # (T,2)
                "action": np.load(io.BytesIO(sample["action.npy"])),  # (T,A) one-hot
                "key": sample["__key__"],
            }

        return decode

    def __iter__(self):
        V, stride = self.V, self.start_stride
        K = build_intrinsics(V, self.H, self.W, self.fov, self.fov_h)
        stream = load_webdataset(
            self.urls,
            self._decode_full(),
            stage="encode",  # anything but "train": finite, unshuffled
            shuffle_shards=False,
            shuffle_buffer=0,
            resampled=False,
            split=True,
        )
        for ep in stream:
            img, pos, head, act, key = ep["image"], ep["pos"], ep["head"], ep["action"], ep["key"]
            T = img.shape[0]
            if T < V:
                continue

            for start in range(0, T - V + 1, stride):
                sl = slice(start, start + V)
                clip = torch.from_numpy(img[sl].copy()).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
                if clip.shape[-2:] != (self.H, self.W):
                    clip = F.interpolate(clip, size=(self.H, self.W), mode="bilinear", align_corners=False)

                c2w = agent_pose_to_c2w(
                    pos[sl],
                    head[sl],
                    eye_height=self.eye_height,
                    pitch_deg=self.pitch_deg,
                )
                yield {
                    "image": clip,
                    "intrinsics": K,
                    "extrinsics": c2w,
                    "frame_indices": torch.arange(start, start + V, dtype=torch.long),
                    "agent_pos": torch.from_numpy(pos[sl].copy().astype(np.float32)),
                    "agent_dir": torch.from_numpy(head[sl].copy().astype(np.float32)),
                    "action": torch.from_numpy(act[sl].copy().astype(np.float32)),
                    "scene": f"{key}_s{start:04d}",
                }


def minecraft_encode_collate(batch: list[dict]) -> dict:
    """Collate encode windows."""
    return stack_collate(
        batch,
        required=(
            "image",
            "intrinsics",
            "extrinsics",
            "frame_indices",
            "agent_pos",
            "agent_dir",
            "action",
            "scene",
        ),
    )


def build_minecraft_dataloaders(
    cfg, seed: int, train_batch_size: int, num_eval: int | None = None, split: str = "train"
):
    """Build the Minecraft train/eval dataloaders of ``cfg.mode`` (``"pixel"``, the default, or ``"latent"``).

    Returns:
        ``(train_loader, train_ds, eval_ds)``; see the two builders for the ``split`` values.
    """
    return build_mode_dataloaders(
        build_minecraft_pixel_dataloaders,
        build_encoded_minecraft_dataloaders,
        cfg,
        seed,
        train_batch_size,
        num_eval,
        split,
    )


_ENCODED_SUFFIXES = (
    "latents.npy",
    "frame_indices.npy",
    "agent_pos.npy",
    "agent_dir.npy",
    "action.npy",
    "metadata.json",
)


def _encoded_collate(batch: list[dict]) -> dict:
    """Collate latent windows; the agent and action tracks are kept when the shards carry them."""
    return stack_collate(
        batch,
        required=("latents", "intrinsics", "c2w", "scene", "frame_indices"),
        optional=("agent_pos", "agent_dir", "action"),
        by_first=True,
    )


class StreamingEncodedMinecraftDataset(IterableDataset):
    """Stream the encoder's Minecraft latent shards.

    As :class:`data.dataset_maze.StreamingEncodedMazeDataset`, except that the camera rig comes from the
    config, not from module constants: the eye height cancels under frame-0 rebasing, the FoV does not.
    """

    def __init__(
        self,
        cfg,
        stage: str = "train",
        seed: int = 0,
        exclude_episodes: set | None = None,
        split: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.seed = seed
        self.exclude_episodes = exclude_episodes or set()
        self.split = bool(split)
        self.shuffle_shards = bool(cfg.get("shuffle_shards", True))
        self.resampled = bool(cfg.get("resampled", True))
        self.shuffle_buffer = int(cfg.get("shuffle_buffer", 100))
        self.eye_height = float(cfg.get("eye_height", 1.62))
        self.fov = float(cfg.get("fov_vertical_deg", MINECRAFT_FOV_DEG))
        self.pitch_deg = float(cfg.get("camera_pitch_deg", 0.0))
        _fh = cfg.get("fov_horizontal_deg", None)
        self.fov_h = None if _fh is None else float(_fh)
        # clip_frames: crop each window to a random contiguous run of this many latent frames (None = the
        # whole window). A full stride-1 window (601 frames) can exceed GPU memory; a fresh offset per
        # read keeps the whole window reachable.
        _cf = cfg.get("clip_frames", None)
        self.clip_frames = None if _cf is None else int(_cf)

        data_root = Path(cfg.data_root)
        urls = sorted(data_root.glob("shard-*.tar"))
        max_shards = cfg.get("max_shards", None)
        if max_shards is not None:
            urls = urls[: int(max_shards)]

        if not urls:
            raise RuntimeError(f"no shard-*.tar under {data_root}")

        self.urls = [str(p) for p in urls]
        self.num_frames = probe_num_frames(urls[0])

    def _decode(self):
        exclude = self.exclude_episodes

        def decode(sample):
            sample = sanitize_sample(sample, _ENCODED_SUFFIXES)
            sid = sample["__key__"]
            if episode_key(sid) in exclude:
                return None

            lat = np.load(io.BytesIO(sample["latents.npy"]))  # (T,C,h,w)
            md = json.loads(sample["metadata.json"])
            # clip_frames: the cameras and tracks below are cropped with the same slice, which is valid only
            # at temporal_stride 1 (pixel and latent indices coincide).
            sl = slice(None)
            if self.clip_frames is not None and lat.shape[0] > self.clip_frames:
                assert int(md.get("temporal_stride", 1)) == 1, "clip_frames assumes stride-1 shards"
                # The crop offset uses the global NumPy RNG and is not tied to the run seed.
                o = int(np.random.randint(0, lat.shape[0] - self.clip_frames + 1))
                sl = slice(o, o + self.clip_frames)
                lat = lat[sl]
            # No stride subsampling: c2w / K stay at the input rate and the models fold them.
            c2w = agent_pose_to_c2w(
                np.load(io.BytesIO(sample["agent_pos.npy"]))[sl],
                np.load(io.BytesIO(sample["agent_dir.npy"]))[sl],
                eye_height=self.eye_height,
                pitch_deg=self.pitch_deg,
            )
            K = build_intrinsics(
                c2w.shape[0], int(md["image_height"]), int(md["image_width"]), self.fov, self.fov_h
            )
            fi = np.load(io.BytesIO(sample["frame_indices.npy"])).astype(np.int64)[sl]
            out = {
                "latents": torch.from_numpy(lat.astype(np.float32)),
                "intrinsics": K,
                "c2w": c2w,
                "scene": sid,
                "frame_indices": torch.from_numpy(fi),
            }

            for k in ("agent_pos", "agent_dir", "action"):  # optional members
                if f"{k}.npy" in sample:
                    out[k] = torch.from_numpy(np.load(io.BytesIO(sample[f"{k}.npy"]))[sl].astype(np.float32))

            return out

        return decode

    def __iter__(self):
        yield from load_webdataset(
            self.urls,
            self._decode(),
            stage=self.stage,
            shuffle_shards=self.shuffle_shards,
            shuffle_buffer=self.shuffle_buffer,
            resampled=self.resampled,
            split=self.split,
            base_seed=self.seed,
        )


def build_encoded_minecraft_dataloaders(
    cfg, seed: int, train_batch_size: int, num_eval: int | None = None, split: str = "train"
) -> tuple[DataLoader | None, InMemoryDataset, InMemoryDataset]:
    """Build the latent Minecraft train loader and eval sets; see :func:`build_latent_dataloaders`."""
    return build_latent_dataloaders(
        StreamingEncodedMinecraftDataset, _encoded_collate, cfg, seed, train_batch_size, num_eval, split
    )
