"""Schema-agnostic WebDataset streaming plumbing shared by the dataset loaders.

Helpers used by both the maze (``dataset_maze``) and Minecraft (``dataset_minecraft``) loaders: a
member-key sanitizer, a per-worker seed, the ``wds.WebDataset`` pipeline builder, an in-memory
map-style wrapper for the drained eval set, the collate and the train/eval loader builders. The caller
supplies the member ``suffixes``, the per-sample ``decode`` and the dataset class.
"""

from __future__ import annotations

import io
import itertools
import os
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import webdataset as wds
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, get_worker_info
from webdataset import shardlists


def shard_urls(roots) -> list[str]:
    """Return every ``shard-*.tar`` under ``roots``, sorted within each root.

    Raises:
        FileNotFoundError: If no root holds a shard.
    """
    urls = [str(p) for root in roots for p in sorted(Path(root).glob("shard-*.tar"))]
    if not urls:
        raise FileNotFoundError(f"No shard-*.tar found in any of: {roots}")

    return urls


def probe_num_frames(shard: Path) -> int:
    """Return the frame count of an encoded shard's first ``latents.npy`` member (one tar read)."""
    with tarfile.open(shard) as tf:
        name = next(m.name for m in tf.getmembers() if m.name.endswith(".latents.npy"))
        return int(np.load(io.BytesIO(tf.extractfile(name).read())).shape[0])


def stack_collate(
    batch: list[dict], required: tuple[str, ...], optional: tuple[str, ...] = (), by_first: bool = False
) -> dict:
    """Stack the ``required`` keys and the ``optional`` ones the batch carries.

    ``scene`` stays a list of ids and ``scene_id`` becomes a long tensor; every other key is stacked.

    Args:
        batch: The samples.
        required: Keys every sample holds, in output order.
        optional: Keys kept only when present.
        by_first: Decide an optional key's presence from the first sample alone (the encoded-shard
            collates); otherwise it must be in every sample (the raw-pixel collates).

    Returns:
        The collated batch.
    """
    out = {}
    for k in required:
        if k == "scene":
            out[k] = [b[k] for b in batch]
        elif k == "scene_id":
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)

    for k in optional:
        present = (k in batch[0]) if by_first else all(k in b for b in batch)
        if present:
            out[k] = torch.stack([b[k] for b in batch], dim=0)

    return out


def sanitize_sample(sample: dict, suffixes: tuple[str, ...]) -> dict:
    """Remap WebDataset-split keys back to the bare member suffixes in ``suffixes``.

    WebDataset groups a tar's members by the substring before the first dot, so ``0000123.agent_pos.npy``
    arrives keyed ``agent_pos.npy``; keys with extra dots can be mangled, hence the match by suffix.
    """
    clean = {}
    for k, v in sample.items():
        if k.startswith("__"):
            clean[k] = v
            continue
        for s in suffixes:
            if k.endswith(s):
                clean[s] = v
                break
        else:
            clean[k] = v
    return clean


def worker_seed(base_seed: int) -> int:
    """Return a seed distinct per (rank, dataloader worker), so windows and shuffles differ."""
    wi = get_worker_info()
    worker_id = wi.id if wi is not None else 0
    rank = int(os.environ.get("RANK", 0))
    return int(base_seed) + worker_id + rank * 10_000


def load_webdataset(
    urls,
    decode,
    stage: str,
    shuffle_shards: bool,
    shuffle_buffer: int,
    resampled: bool,
    split: bool,
    empty_check: bool = False,
    base_seed: int | None = None,
):
    """Build the ``wds.WebDataset`` pipeline of one stream and return its iterator.

    Args:
        urls: Shard tar paths.
        decode: Maps a raw wds sample to the training dict; a ``None`` result drops the sample.
        stage: ``"train"`` enables the shuffles and, if requested, resampling.
        shuffle_shards: Shuffle the shard list and the sample buffer (train only).
        shuffle_buffer: Sample-level shuffle buffer size.
        resampled: Infinite resampled shard stream per worker (train only); turns the node/worker
            split off and lifts the ``#shards >= nodes * workers`` requirement.
        split: Split the shards across nodes and workers (off for a whole-stream eval).
        empty_check: Keep ``False`` so a worker with zero shards does not raise.
        base_seed: Run seed; ``None`` leaves the stream unseeded (not reproducible).

    Returns:
        An iterator over the decoded samples.
    """
    is_resampled = resampled and stage == "train"
    do_split = split and not is_resampled
    do_shuffle = shuffle_shards and stage == "train"
    wseed = worker_seed(base_seed) if base_seed is not None else None

    dataset = wds.WebDataset(
        urls,
        nodesplitter=wds.split_by_node if do_split else None,
        workersplitter=wds.split_by_worker if do_split else None,
        shardshuffle=do_shuffle if not is_resampled else False,
        resampled=is_resampled,
        empty_check=empty_check,
        seed=wseed,
        detshuffle=wseed is not None,
    )
    # WebDataset builds ResampledShardList unseeded, and its deterministic=False default mixes in
    # pid/time/urandom, so the stream would never replay. Swap in a seeded one.
    if is_resampled and wseed is not None:
        for i, stg in enumerate(dataset.pipeline):
            if isinstance(stg, shardlists.ResampledShardList):
                dataset.pipeline[i] = shardlists.ResampledShardList(
                    urls, seed=wseed, worker_seed=lambda: wseed, deterministic=True
                )
                break

    if stage == "train" and do_shuffle:
        dataset = dataset.shuffle(shuffle_buffer, seed=wseed)

    dataset = dataset.map(decode).select(lambda s: s is not None)
    return iter(dataset)


class InMemoryDataset(Dataset):
    """Map-style wrapper over pre-drained samples, for the eval sets ``evaluate()`` indexes by position.

    ``num_frames`` mirrors the stream's clip length, for the log line.
    """

    def __init__(self, samples: list[dict], num_frames: int):
        self.samples = samples
        self.num_frames = num_frames

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def episode_key(scene_id: str) -> str:
    """Return the episode key of an encoded window id (``'0000000_s0150'`` -> ``'0000000'``)."""
    return scene_id.split("_s")[0]


def drain_distinct_episodes(stream, n: int) -> list[dict]:
    """Drain ``n`` samples, at most one window per episode.

    The windows of an episode overlap heavily, so the first ``n`` in shard order would
    be ``n`` near-duplicates of one episode.
    """
    out, seen = [], set()
    for s in stream:
        ep = episode_key(s["scene"])
        if ep in seen:
            continue

        seen.add(ep)
        out.append(s)
        if len(out) >= n:
            break

    return out


def build_pixel_dataloaders(
    stream_cls,
    train_scfg,
    collate,
    cfg,
    seed: int,
    train_batch_size: int,
    num_eval: int | None = None,
    split: str = "train",
) -> tuple[DataLoader | None, Dataset, Dataset]:
    """Build one world's raw-pixel train loader and its small in-memory eval set.

    The train loader is a resampled stream (``wds`` node/worker split, no ``DistributedSampler``). The eval
    set is ``num_eval`` samples drained from a finite, unshuffled ``eval_roots`` stream, so ``evaluate()``
    can index it by position.

    Args:
        stream_cls: The world's raw-pixel dataset, built as ``stream_cls(stream_cfg, stage, seed)``.
        train_scfg: Its config dataclass for the train stream.
        collate: The world's batch collate.
        cfg: The ``data`` config block (``roots`` / ``eval_roots`` / ``num_views`` / ``num_eval``).
        seed: Base seed; the eval stream uses ``seed + 1_000_000``.
        train_batch_size: Batch size of the train loader.
        num_eval: Eval scenes to drain; falls back to ``cfg.num_eval``.
        split: ``"train"``; ``"eval"`` skips the train loader; ``"eval_stream"`` returns the eval stream
            itself, lazy and unsplit (every DDP rank sees all of it), for sets too large to hold.

    Returns:
        ``(train_loader, eval_ds, eval_ds)``: the eval set doubles as the eval-on-train set, and
        ``train_loader`` is ``None`` unless ``split == "train"``.
    """
    n_eval = int(num_eval if num_eval is not None else cfg.get("num_eval", 4))
    nw = int(cfg.get("num_workers", 0))

    eval_roots = cfg.get("eval_roots", None) or cfg.roots
    eval_scfg = replace(
        train_scfg,
        roots=[Path(r) for r in eval_roots],
        shuffle_shards=False,
        resampled=False,
    )
    if split == "eval_stream":
        ds = stream_cls(replace(eval_scfg, split=False), "eval", seed + 1_000_000)
        return None, ds, ds

    # Drained with the node/worker split on, so under DDP each rank holds a different eval set.
    eval_samples = list(itertools.islice(iter(stream_cls(eval_scfg, "eval", seed + 1_000_000)), n_eval))
    eval_ds = InMemoryDataset(eval_samples, int(cfg.num_views))
    if split == "eval":
        return None, eval_ds, eval_ds

    train_loader = DataLoader(
        stream_cls(train_scfg, "train", seed),
        batch_size=train_batch_size,
        num_workers=nw,
        pin_memory=True,
        collate_fn=collate,
        drop_last=True,
        persistent_workers=nw > 0,
    )
    return train_loader, eval_ds, eval_ds


def build_latent_dataloaders(
    stream_cls,
    collate,
    cfg,
    seed: int,
    train_batch_size: int,
    num_eval: int | None = None,
    split: str = "train",
) -> tuple[DataLoader | None, InMemoryDataset, InMemoryDataset]:
    """Build one world's latent train loader and its small in-memory eval and eval-on-train sets.

    The train loader is a resampled stream (``wds`` node/worker split, no ``DistributedSampler``). Both
    diagnostic sets are drained once, one window per episode, from finite, unshuffled, unsplit streams, so
    every rank holds the same scenes. Eval scenes come from ``cfg.eval_data_root`` when set; otherwise they
    are held out of ``cfg.data_root`` by whole episode (their other windows would overlap the eval ones).

    Args:
        stream_cls: The world's latent dataset, built as
            ``stream_cls(cfg, stage, seed, exclude_episodes=..., split=...)``.
        collate: The world's batch collate.
        cfg: The ``data`` config block (``data_root`` / ``eval_data_root`` / ``num_eval``).
        seed: Base seed; the eval and eval-on-train streams use ``seed + 1_000_000`` and
            ``seed + 2_000_000``.
        train_batch_size: Batch size of the train loader.
        num_eval: Eval scenes to drain; falls back to ``cfg.num_eval`` (default 4).
        split: ``"train"``, or ``"eval"`` for the eval set alone (needs ``cfg.eval_data_root``).

    Returns:
        ``(train_loader, train_eval_ds, eval_ds)``: ``train_eval_ds`` is an 8-scene slice of the train
        distribution. With ``split == "eval"``: ``(None, eval_ds, eval_ds)``.

    Raises:
        ValueError: If ``split == "eval"`` and ``cfg.eval_data_root`` is unset.
    """
    n_eval = int(num_eval if num_eval is not None else cfg.get("num_eval", 4))
    nw = int(cfg.get("num_workers", 0))

    eval_root = cfg.get("eval_data_root", None)
    if split == "eval" and eval_root is None:
        raise ValueError("split='eval' requires cfg.eval_data_root (encoded eval-split shard dir)")

    eval_cfg = OmegaConf.merge(cfg, {"data_root": str(eval_root)}) if eval_root else cfg
    eval_stream = stream_cls(eval_cfg, "eval", seed + 1_000_000, split=False)
    eval_samples = drain_distinct_episodes(iter(eval_stream), n_eval)
    eval_ds = InMemoryDataset(eval_samples, eval_stream.num_frames)
    if split == "eval":
        return None, eval_ds, eval_ds

    # A dedicated eval root is disjoint already and needs no exclusion.
    exclude = set() if eval_root else {episode_key(s["scene"]) for s in eval_samples}

    train_eval_stream = stream_cls(cfg, "eval", seed + 2_000_000, exclude_episodes=exclude, split=False)
    train_eval_samples = drain_distinct_episodes(iter(train_eval_stream), 8)
    train_eval_ds = InMemoryDataset(train_eval_samples, eval_stream.num_frames)

    train_stream = stream_cls(cfg, "train", seed, exclude_episodes=exclude)
    train_loader = DataLoader(
        train_stream,
        batch_size=train_batch_size,
        num_workers=nw,
        pin_memory=True,
        collate_fn=collate,
        drop_last=True,
        persistent_workers=nw > 0,
    )
    return train_loader, train_eval_ds, eval_ds


def build_mode_dataloaders(
    pixel_builder, latent_builder, cfg, seed: int, train_batch_size: int, num_eval=None, split="train"
):
    """Dispatch on ``cfg.mode``: ``"pixel"`` (the default; raw 0-1 RGB) or ``"latent"`` (VAE latents).

    Raises:
        ValueError: If ``cfg.mode`` is neither.
    """
    mode = str(cfg.get("mode", "pixel"))
    if mode == "pixel":
        return pixel_builder(cfg, seed, train_batch_size, num_eval, split=split)

    if mode == "latent":
        return latent_builder(
            cfg, seed=seed, train_batch_size=train_batch_size, num_eval=num_eval, split=split
        )

    raise ValueError(f"data.mode must be 'pixel' or 'latent', got {mode!r}")
