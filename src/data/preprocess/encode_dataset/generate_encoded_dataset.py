"""Offline VAE encoder for the raw Memory-Maze / Minecraft shards.

Streams the raw-pixel episodes through the frozen VAE and writes the latent WebDataset shards the latent
loaders read (``StreamingEncodedMazeDataset`` / ``StreamingEncodedMinecraftDataset``). ``data.dataset``
(``maze`` default | ``minecraft``) picks the input stream through :func:`data.build_encode_dataset`.

The input is a finite, deterministic pass over every ``start_stride``-spaced ``num_views`` window of each
episode. Each rank gets a disjoint slice of episodes (``wds`` node split) and writes its own
``shard-<rank>-NNNNNN.tar``. Resume is a coarse skip-count: a rank counts the samples already in its
shards and skips that many of the stream (a few windows may be re-encoded or dropped at the seam).

Output shard layout (one sample per encoded window)::

    __key__:            "<episode_key>_s{start:04d}"
    latents.npy:        float16 (T', C, lH, lW)    -- VAE latents (src/model/vae/registry.py)
    cameras.npy:        float32 (V, 18)            -- RE10K rows (normalized K + 3x4 w2c); only if write_cameras
    frame_indices.npy:  int32   (V,)               -- window's absolute episode frame positions
    maze_layout.npy:    uint8   (15, 15)           -- maze only: the episode's grid (constant per episode)
    agent_pos.npy:      float32 (V, 2|3)           -- raw agent position (maze cell xy; Minecraft adds height)
    agent_dir.npy:      float32 (V, 2)             -- raw agent unit heading (top-down map)
    action.npy:         float32 (V, A)             -- minecraft only: one-hot action track
    metadata.json:      JSON (temporal_stride, vae_kind, vae_checkpoint, input/latent dims, scene_id, timing)

Run (see scripts/data/encode_maze.sh and scripts/data/encode_loopcraft.sh)::

    accelerate launch --multi_gpu --num_processes <N> \\
        -m src.data.preprocess.encode_dataset.generate_encoded_dataset [hydra overrides...]
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import hydra
import numpy as np
import torch
import torch.utils.data
import webdataset as wds
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

import src.configuration.resolvers as resolvers  # noqa: F401 -- registers Hydra resolvers
from src.data import build_encode_dataset
from src.data.camera_geometry import c2w_K_to_cameras_row
from src.model.vae.vae_utils import vae_encode, vae_from_cfg


def _numpy_to_bytes(arr: np.ndarray) -> bytes:
    """Serialize a numpy array to ``np.save`` bytes (with header)."""
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _scan_existing_shards(out_dir: Path, rank: int) -> tuple[int, int]:
    """Return ``(total_samples, max_shard_index)`` already written by this rank.

    Counts ``.metadata.json`` members per shard; deletes any shard that fails to open
    (interrupted write) so the fresh run overwrites it cleanly.
    """
    total, valid = 0, []
    for tar_path in sorted(out_dir.glob(f"shard-{rank:03d}-*.tar")):
        m = re.match(rf"shard-{rank:03d}-(\d+)\.tar", tar_path.name)
        if not m:
            continue
        try:
            with tarfile.open(tar_path) as tf:
                total += sum(1 for n in tf.getnames() if n.endswith(".metadata.json"))
            valid.append(int(m.group(1)))
        except Exception as e:  # noqa: BLE001 -- corrupt/partial shard: drop it
            tqdm.write(f"[rank {rank}] removing corrupt shard {tar_path.name} ({e})")
            tar_path.unlink(missing_ok=True)

    return total, (max(valid) if valid else -1)


@hydra.main(version_base=None, config_path="../../../../configs", config_name="data_prep/encode_maze")
def main(cfg: DictConfig) -> None:
    """Encode this rank's slice of the raw stream into latent shards."""
    OmegaConf.resolve(cfg)

    accelerator = Accelerator()
    rank, world = accelerator.process_index, accelerator.num_processes
    # Single-process re-run of one rank of a larger run (e.g. after an OOM): ENCODE_RANK / ENCODE_WORLD pin
    # the shard naming and the resume scan, and RANK / WORLD_SIZE in the env pin the wds node split.
    rank = int(os.environ.get("ENCODE_RANK", rank))
    world = int(os.environ.get("ENCODE_WORLD", world))
    device = accelerator.device
    is_main = accelerator.is_main_process
    torch.cuda.set_device(accelerator.local_process_index)

    dcfg = cfg.data
    V = int(dcfg.num_views)
    stride = int(cfg.get("start_stride", 50))
    H, W = int(dcfg.get("height", 64)), int(dcfg.get("width", 64))
    res_tag = f"{V}x{H}x{W}"
    out_dir = Path(cfg.output_dir) / res_tag / f"{cfg.stage}-scenes"
    out_dir.mkdir(parents=True, exist_ok=True)
    tz = ZoneInfo(cfg.timezone)

    # Per-rank target when max_scenes caps the run (e.g. smoke tests); None = encode everything.
    target_per_rank = math.ceil(int(cfg.max_scenes) / world) if cfg.get("max_scenes", None) else None

    # ---- Resume: count this rank's already-written samples, skip that many. ----
    existing, max_shard = _scan_existing_shards(out_dir, rank)
    to_skip = existing
    if is_main:
        print(f"[encode] out_dir={out_dir}  V={V}  start_stride={stride}  world={world}")
        print(f"[rank {rank}] resume: {existing} existing samples across shard<= {max_shard}; skipping them.")

    if target_per_rank is not None and existing >= target_per_rank:
        print(f"[rank {rank}] target {target_per_rank} already met ({existing}); exiting.")
        return

    # ---- Data: finite deterministic multi-window stream + CPU prefetch. ----
    ds, collate = build_encode_dataset(dcfg, start_stride=stride, seed=cfg.seed)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=int(cfg.batch_size),
        num_workers=int(cfg.get("num_dataloader_workers", 4)),
        collate_fn=collate,
        pin_memory=True,
    )

    # ---- Models: VAE encoder. ----
    vae_kind = str(cfg.get("kind", "wan"))
    if is_main:
        print(f"[encode] loading {vae_kind} VAE encoder ...")

    # The model/vae member sits at the root (model/vae@_global_): kind, checkpoint and stats travel
    # together, since they define how these shards are whitened and whatever decodes them later
    # must use the same member.
    encoder, _ = vae_from_cfg(cfg)
    if encoder is None:
        raise RuntimeError(f"VAE encoder failed to load from {cfg.vae_path}")
    # Pixel frames per latent frame: 4 for Wan (its causal fold), the member's frame_stride for
    # millivid. Latent j sits at pixel frame j * stride in both cases.
    temporal_stride = int(getattr(encoder, "temporal_stride", 4))

    sink = wds.ShardWriter(
        str(out_dir / f"shard-{rank:03d}-%06d.tar"),
        maxcount=int(cfg.scenes_per_shard),
        maxsize=900_000_000,
        start_shard=max_shard + 1,
    )

    n_ok = 0
    pbar = tqdm(total=target_per_rank, desc=f"GPU {rank}", unit="win", disable=not is_main)
    for batch in loader:
        B = len(batch["scene"])

        # Coarse skip-count resume: drop whole prefetched batches, then a partial one at the seam.
        if to_skip:
            if to_skip >= B:
                to_skip -= B
                continue

            batch = {k: v[to_skip:] for k, v in batch.items()}
            to_skip = 0
            B = len(batch["scene"])

        latents = vae_encode(encoder, batch["image"].to(device))  # (B, T', C, lH, lW) f16

        for i in range(B):
            lat = latents[i].cpu().numpy()  # (T', C, lH, lW) float16
            fi = batch["frame_indices"][i].numpy().astype(np.int32)  # (V,)
            T_lat, _, lH, lW = lat.shape
            sample = {
                "__key__": batch["scene"][i],
                "latents.npy": _numpy_to_bytes(lat),
                "frame_indices.npy": _numpy_to_bytes(fi),
                "metadata.json": json.dumps(
                    {
                        "scene_id": batch["scene"][i],
                        "dataset_name": cfg.data.get("name", "maze_streaming"),
                        "encoding_timestamp": datetime.now(tz=tz).isoformat(),
                        "image_height": H,
                        "image_width": W,
                        "num_input_frames": int(len(fi)),
                        "num_latent_frames": int(T_lat),
                        "latent_height": int(lH),
                        "latent_width": int(lW),
                        "temporal_stride": temporal_stride,
                        "vae_kind": vae_kind,
                        "vae_checkpoint": Path(str(cfg.vae_path)).name,
                    }
                ),
            }
            # Normalized K + 3x4 w2c of the frame-0-rebased poses, as RE10K rows.
            if cfg.get("write_cameras", False):
                cams = c2w_K_to_cameras_row(batch["extrinsics"][i], batch["intrinsics"][i]).numpy()  # (V, 18)
                sample["cameras.npy"] = _numpy_to_bytes(cams.astype(np.float32))

            # The maze layout is constant per episode and stored with every window.
            if "maze_layout" in batch:
                sample["maze_layout.npy"] = _numpy_to_bytes(batch["maze_layout"][i].numpy().astype(np.uint8))

            # Raw agent trajectory for the top-down map (the frame-0-rebased cameras above cannot be
            # placed on the world grid), plus the action track where the dataset has one (Minecraft
            # only). Stored at the window's pixel rate, like frame_indices.
            for k in ("agent_pos", "agent_dir", "action"):
                if k in batch:
                    sample[f"{k}.npy"] = _numpy_to_bytes(batch[k][i].numpy().astype(np.float32))

            sink.write(sample)
            n_ok += 1
            pbar.update(1)

            if target_per_rank is not None and existing + n_ok >= target_per_rank:
                break

        if target_per_rank is not None and existing + n_ok >= target_per_rank:
            break

    sink.close()
    pbar.close()
    print(f"[rank {rank}] done -- wrote {n_ok} windows (total on disk this rank: {existing + n_ok}).")

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
