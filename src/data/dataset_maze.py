"""Streaming loaders for the Memory-Maze shards: raw pixels, the encoder's input windows and the latents.

The converter (``mmz-convert-zip``) writes ``shard-%06d.tar`` under ``data/maze/raw/{train,eval}``,
one sample per ~1001-frame episode, with flat members ``<key>.image.npy`` / ``.depth.npy`` /
``.agent_pos.npy`` / ``.agent_dir.npy`` / ``.maze_layout.npy`` / ``.json``.

Every loader is an iterable ``wds.WebDataset`` pipeline (node and worker shard split, no
``DistributedSampler``); the sample layouts are in the package docstring.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from .camera_geometry import (
    _ENCODED_EYE_HEIGHT,
    _ENCODED_FOV_VERTICAL_DEG,
    MEMORY_MAZE_CAMERA_PITCH_DEG,
    agent_pose_to_c2w,
    build_intrinsics,
)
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

# Members the converter writes per episode.
_RAW_SUFFIXES = (
    "image.npy",
    "depth.npy",
    "agent_pos.npy",
    "agent_dir.npy",
    "maze_layout.npy",
    "json",
)


@dataclass
class MazeStreamingDatasetCfg:
    """Settings of the raw-pixel maze stream."""

    name: Literal["maze_streaming"] = "maze_streaming"
    roots: list[Path] = field(default_factory=list)  # dirs of shard-*.tar
    num_views: int = 36
    height: int = 64
    width: int = 64
    eye_height: float = 0.45
    fov_vertical_deg: float = 80.0
    camera_pitch_deg: float = MEMORY_MAZE_CAMERA_PITCH_DEG
    shuffle_shards: bool = True
    resampled: bool = True
    shuffle_buffer: int = 100
    split: bool = True  # wds node/worker shard split; False = the full stream on every rank


class MazeStreamingDataset(IterableDataset):
    """Stream raw Memory-Maze episodes as one random ``num_views`` window each."""

    def __init__(self, cfg: MazeStreamingDatasetCfg, stage: str = "train", seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.seed = seed
        self.urls = shard_urls(cfg.roots)

    def _decode(self, rng):
        H, W, V = self.cfg.height, self.cfg.width, self.cfg.num_views
        K = build_intrinsics(V, H, W, self.cfg.fov_vertical_deg)

        def decode(sample):
            sample = sanitize_sample(sample, _RAW_SUFFIXES)
            img = np.load(io.BytesIO(sample["image.npy"]))  # (T,H,W,3) uint8
            pos = np.load(io.BytesIO(sample["agent_pos.npy"]))  # (T,2)
            head = np.load(io.BytesIO(sample["agent_dir.npy"]))  # (T,2)
            T = img.shape[0]
            start = int(rng.integers(0, T - V + 1)) if T > V else 0
            sl = slice(start, start + V)

            clip = torch.from_numpy(img[sl].copy())
            clip = clip.permute(0, 3, 1, 2).contiguous().float().div_(255.0)
            c2w = agent_pose_to_c2w(
                pos[sl],
                head[sl],
                eye_height=self.cfg.eye_height,
                pitch_deg=self.cfg.camera_pitch_deg,
            )

            out = {
                "image": clip,
                "scene_id": 0,
                "intrinsics": K,
                "extrinsics": c2w,
                # The raw track in absolute maze-cell coordinates (unlike c2w), for the top-down map.
                "agent_pos": torch.from_numpy(pos[sl].copy().astype(np.float32)),
                "agent_dir": torch.from_numpy(head[sl].copy().astype(np.float32)),
                "scene": sample["__key__"],
            }
            if "maze_layout.npy" in sample:
                out["maze_layout"] = torch.from_numpy(np.load(io.BytesIO(sample["maze_layout.npy"])).copy())

            if "depth.npy" in sample:
                d = np.load(io.BytesIO(sample["depth.npy"]))[sl].astype(np.float32)
                d[~np.isfinite(d)] = 0.0  # sky/inf -> invalid
                out["depth"] = torch.from_numpy(d)

            return out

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


def maze_stream_collate(batch: list[dict]) -> dict:
    """Collate raw-pixel samples; depth, layout and poses are kept when every sample has them."""
    return stack_collate(
        batch,
        required=("image", "scene_id", "intrinsics", "extrinsics", "scene"),
        optional=("depth", "maze_layout", "agent_pos", "agent_dir"),
    )


def build_maze_pixel_dataloaders(
    cfg, seed: int, train_batch_size: int, num_eval: int | None = None, split: str = "train"
) -> tuple[DataLoader | None, InMemoryDataset, InMemoryDataset]:
    """Build the raw-pixel maze train loader and eval set; see :func:`build_pixel_dataloaders`."""
    train_scfg = MazeStreamingDatasetCfg(
        roots=[Path(r) for r in cfg.roots],
        num_views=int(cfg.num_views),
        height=int(cfg.get("height", 64)),
        width=int(cfg.get("width", 64)),
        eye_height=float(cfg.get("eye_height", 0.45)),
        fov_vertical_deg=float(cfg.get("fov_vertical_deg", 80.0)),
        camera_pitch_deg=float(cfg.get("camera_pitch_deg", MEMORY_MAZE_CAMERA_PITCH_DEG)),
        shuffle_shards=bool(cfg.get("shuffle_shards", True)),
        resampled=bool(cfg.get("resampled", True)),
        shuffle_buffer=int(cfg.get("shuffle_buffer", 100)),
    )
    return build_pixel_dataloaders(
        MazeStreamingDataset, train_scfg, maze_stream_collate, cfg, seed, train_batch_size, num_eval, split
    )


class MazeEncodeStreamingDataset(IterableDataset):
    """Finite, deterministic pass over the raw shards for the offline VAE encoder.

    Yields every ``start_stride``-spaced ``num_views`` window of each episode, unshuffled (the config's
    ``resampled`` / ``shuffle_shards`` are ignored), so a multi-GPU split is reproducible and a skip-count
    resume lands on a stable boundary.
    """

    def __init__(self, cfg, start_stride: int, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.start_stride = max(1, int(start_stride))
        self.seed = seed
        self.H = int(cfg.get("height", 64))
        self.W = int(cfg.get("width", 64))
        self.V = int(cfg.num_views)
        self.eye_height = float(cfg.get("eye_height", 0.45))
        self.fov = float(cfg.get("fov_vertical_deg", 80.0))
        self.pitch_deg = float(cfg.get("camera_pitch_deg", MEMORY_MAZE_CAMERA_PITCH_DEG))
        self.urls = shard_urls(cfg.roots)

    def _decode_full(self):
        """Return the whole episode; the windows are cut in ``__iter__``."""

        def decode(sample):
            sample = sanitize_sample(sample, _RAW_SUFFIXES)
            out = {
                "image": np.load(io.BytesIO(sample["image.npy"])),  # (T,H,W,3) uint8
                "pos": np.load(io.BytesIO(sample["agent_pos.npy"])),  # (T,2)
                "head": np.load(io.BytesIO(sample["agent_dir.npy"])),  # (T,2)
                "key": sample["__key__"],
            }
            if "maze_layout.npy" in sample:
                out["maze"] = np.load(io.BytesIO(sample["maze_layout.npy"]))  # (15,15) uint8

            return out

        return decode

    def __iter__(self):
        V, stride = self.V, self.start_stride
        K = build_intrinsics(V, self.H, self.W, self.fov)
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
            img, pos, head, key = ep["image"], ep["pos"], ep["head"], ep["key"]
            maze = ep.get("maze")
            T = img.shape[0]
            if T < V:
                continue

            for start in range(0, T - V + 1, stride):
                sl = slice(start, start + V)
                clip = torch.from_numpy(img[sl].copy()).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
                c2w = agent_pose_to_c2w(
                    pos[sl],
                    head[sl],
                    eye_height=self.eye_height,
                    pitch_deg=self.pitch_deg,
                )
                window = {
                    "image": clip,
                    "intrinsics": K,
                    "extrinsics": c2w,
                    "frame_indices": torch.arange(start, start + V, dtype=torch.long),
                    "agent_pos": torch.from_numpy(pos[sl].copy()),
                    "agent_dir": torch.from_numpy(head[sl].copy()),
                    "scene": f"{key}_s{start:04d}",
                }
                if maze is not None:
                    window["maze_layout"] = torch.from_numpy(maze.copy())

                yield window


def maze_encode_collate(batch: list[dict]) -> dict:
    """Collate encode windows."""
    return stack_collate(
        batch,
        required=("image", "intrinsics", "extrinsics", "frame_indices", "agent_pos", "agent_dir", "scene"),
        optional=("maze_layout",),
    )


def build_maze_dataloaders(
    cfg, seed: int, train_batch_size: int, num_eval: int | None = None, split: str = "train"
):
    """Build the maze train/eval dataloaders of ``cfg.mode`` (``"pixel"``, the default, or ``"latent"``).

    Returns:
        ``(train_loader, train_ds, eval_ds)``; see the two builders for the ``split`` values.
    """
    return build_mode_dataloaders(
        build_maze_pixel_dataloaders,
        build_encoded_maze_dataloaders,
        cfg,
        seed,
        train_batch_size,
        num_eval,
        split,
    )


_ENCODED_SUFFIXES = (
    "latents.npy",
    "frame_indices.npy",
    "maze_layout.npy",
    "agent_pos.npy",
    "agent_dir.npy",
    "metadata.json",
    "prompt.txt",
    "camera_prompt.txt",
)


def _c2w_from_agent_trajectory(
    agent_pos: np.ndarray,
    agent_dir: np.ndarray,
    pitch_deg: float = MEMORY_MAZE_CAMERA_PITCH_DEG,
) -> torch.Tensor:
    """Rebuild ``(T, 4, 4)`` c2w from the raw agent trajectory, with the camera mount tilt.

    A caller that slices in time must slice after this (``[::stride]`` starts at 0 and keeps the frame-0
    anchor).
    """
    return agent_pose_to_c2w(agent_pos, agent_dir, _ENCODED_EYE_HEIGHT, pitch_deg=pitch_deg)


def _encoded_collate(batch: list[dict]) -> dict:
    """Collate latent windows; the layout and agent track are kept when the shards carry them."""
    return stack_collate(
        batch,
        required=("latents", "intrinsics", "c2w", "scene", "frame_indices"),
        optional=("maze_layout", "agent_pos", "agent_dir"),
        by_first=True,
    )


class StreamingEncodedMazeDataset(IterableDataset):
    """Stream the encoder's maze latent shards: one window per sample, cameras rebuilt from the agent track.

    The windows of ``exclude_episodes`` (the held-out eval episodes) are dropped in-stream.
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
        # Episode keys ('0000000'), not window ids: one episode owns ~13 heavily overlapping windows.
        self.exclude_episodes = exclude_episodes or set()
        # split=False: every rank sees the whole stream in the same order (a consistent eval set).
        self.split = bool(split)
        self.shuffle_shards = bool(cfg.get("shuffle_shards", True))
        self.resampled = bool(cfg.get("resampled", True))
        self.shuffle_buffer = int(cfg.get("shuffle_buffer", 100))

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

            lat = np.load(io.BytesIO(sample["latents.npy"]))  # (T,16,8,8)
            md = json.loads(sample["metadata.json"])
            # No temporal slicing here: c2w / K stay at the input rate and the models fold them.
            c2w = _c2w_from_agent_trajectory(
                np.load(io.BytesIO(sample["agent_pos.npy"])),
                np.load(io.BytesIO(sample["agent_dir.npy"])),
                pitch_deg=float(self.cfg.get("camera_pitch_deg", MEMORY_MAZE_CAMERA_PITCH_DEG)),
            )
            K = build_intrinsics(
                c2w.shape[0],
                int(md["image_height"]),
                int(md["image_width"]),
                _ENCODED_FOV_VERTICAL_DEG,
            )
            fi = np.load(io.BytesIO(sample["frame_indices.npy"])).astype(np.int64)
            out = {
                "latents": torch.from_numpy(lat.astype(np.float32)),
                "intrinsics": K,
                "c2w": c2w,
                "scene": sid,
                "frame_indices": torch.from_numpy(fi),
            }

            if "maze_layout.npy" in sample:
                out["maze_layout"] = torch.from_numpy(np.load(io.BytesIO(sample["maze_layout.npy"])).copy())

            for k in ("agent_pos", "agent_dir"):
                if f"{k}.npy" in sample:
                    out[k] = torch.from_numpy(np.load(io.BytesIO(sample[f"{k}.npy"])).astype(np.float32))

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


def build_encoded_maze_dataloaders(
    cfg, seed: int, train_batch_size: int, num_eval: int | None = None, split: str = "train"
) -> tuple[DataLoader | None, InMemoryDataset, InMemoryDataset]:
    """Build the latent maze train loader and eval sets; see :func:`build_latent_dataloaders`."""
    return build_latent_dataloaders(
        StreamingEncodedMazeDataset, _encoded_collate, cfg, seed, train_batch_size, num_eval, split
    )
