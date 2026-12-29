"""Dataloaders of the two worlds (Memory Maze, Minecraft / LoopCraft), in pixel and latent space.

The batch contract, per sample (a batch adds a leading ``B``; ``scene`` becomes a list). Every tensor is
float32 unless noted, and every camera track is rebased so its first frame is the identity.

Pixel mode (``data.mode: pixel``), ``V = num_views`` frames:

    image        (V, 3, H, W)   RGB in [0, 1]
    intrinsics   (V, 3, 3)      normalized (fx/W, fy/H, cx = cy = 0.5)
    extrinsics   (V, 4, 4)      camera-to-world
    agent_pos    (V, 2 | 3)     raw agent track (Minecraft adds the height column)
    agent_dir    (V, 2)         unit heading
    scene        str            episode key
    scene_id     int            always 0
    depth        (V, H, W)      maze only; non-finite values zeroed
    maze_layout  (15, 15)       maze only, uint8
    action       (V, A)         Minecraft only, one-hot

Encode windows (the offline VAE encoder's input) hold the pixel keys without ``scene_id`` and ``depth``,
plus ``frame_indices`` ``(V,)`` int64 (the window's positions in its episode); ``scene`` is
``"<episode>_s<start>"``.

Latent mode (``data.mode: latent``), ``T`` latent frames encoded from ``T_in`` input frames
(``T_in = fold * (T - 1) + 1``; fold 4 for the Wan VAE, 1 for the stride-1 MilliVid latents):

    latents        (T, C, h, w)
    c2w            (T_in, 4, 4)   camera-to-world, at the input (pixel) rate
    intrinsics     (T_in, 3, 3)   normalized, input rate
    frame_indices  (T_in,)        int64 positions in the episode
    scene          str            "<episode>_s<start>"
    agent_pos, agent_dir          (T_in, .) when the shards carry them
    action         (T_in, A)      one-hot; row t is the move into input frame t
    maze_layout    (15, 15)       maze only, uint8

Cameras and actions travel at the input rate and the models fold them (``src/data/frames.py``).
"""

from .dataset_maze import (
    MazeEncodeStreamingDataset,
    build_maze_dataloaders,
    maze_encode_collate,
)
from .dataset_minecraft import (
    MinecraftEncodeStreamingDataset,
    build_minecraft_dataloaders,
    minecraft_encode_collate,
)

__all__ = [
    "build_world_dataloaders",
    "build_encode_dataset",
]

# Train / eval dataloader builders keyed by ``cfg.dataset``. Both share the signature
# (cfg, seed, train_batch_size, num_eval, split) -> (train_loader, train_ds, eval_ds).
_WORLD_DATALOADER_BUILDERS = {
    "maze": build_maze_dataloaders,
    "minecraft": build_minecraft_dataloaders,
}


def build_world_dataloaders(cfg, seed, train_batch_size, num_eval=None, split="train"):
    """Dispatch to the maze or Minecraft dataloader builder by ``cfg.dataset``."""
    name = str(cfg.get("dataset", "maze"))
    if name not in _WORLD_DATALOADER_BUILDERS:
        raise ValueError(f"data.dataset must be one of {sorted(_WORLD_DATALOADER_BUILDERS)}, got {name!r}")
    return _WORLD_DATALOADER_BUILDERS[name](cfg, seed, train_batch_size, num_eval=num_eval, split=split)


# Input stream of the offline VAE encoder, keyed by the same ``cfg.dataset``: the finite
# start_stride-windowed dataset class plus its collate.
_ENCODE_DATASET_BUILDERS = {
    "maze": (MazeEncodeStreamingDataset, maze_encode_collate),
    "minecraft": (MinecraftEncodeStreamingDataset, minecraft_encode_collate),
}


def build_encode_dataset(cfg, start_stride: int, seed: int = 0):
    """Return ``(dataset, collate_fn)`` for the offline VAE encoder, keyed by ``cfg.dataset``.

    Args:
        cfg: The ``data`` config block (``roots``/``num_views``/``height``/``width``/camera keys).
        start_stride: Spacing between consecutive windows within an episode.
        seed: Base RNG seed (the encode streams are deterministic; accepted for symmetry).

    Returns:
        ``(dataset, collate_fn)``, both to be passed to a ``DataLoader``.

    Raises:
        ValueError: If ``cfg.dataset`` names no registered encode dataset.
    """
    name = str(cfg.get("dataset", "maze"))
    if name not in _ENCODE_DATASET_BUILDERS:
        raise ValueError(f"data.dataset must be one of {sorted(_ENCODE_DATASET_BUILDERS)}, got {name!r}")

    ds_cls, collate = _ENCODE_DATASET_BUILDERS[name]
    return ds_cls(cfg, start_stride=start_stride, seed=seed), collate
