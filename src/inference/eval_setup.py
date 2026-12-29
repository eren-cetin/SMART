"""Setup shared by the eval tasks: the run config, the checkpoint, the camera rig and the eval stream.

These pieces must stay identical between the tasks so their numbers are comparable; each task keeps its own
rollout loop, metrics block and output naming.
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from src.configuration.legacy import load_stored_run_cfg
from src.data.camera_geometry import rebase_c2w
from src.data.dataset_maze import build_maze_pixel_dataloaders
from src.data.dataset_minecraft import build_minecraft_pixel_dataloaders
from src.model.vae.vae_utils import _get_vae_decoder, _get_vae_encoder, vae_encode
from src.utils.checkpoint import checkpoint_cfg, read_slim

__all__ = [
    "build_eval_stream",
    "camera_pitch",
    "checkpoint_file",
    "checkpoint_step",
    "load_checkpoint_sd",
    "load_run_cfg",
    "load_vae_pair",
    "log_eval_to_wandb",
    "memory_data_cfg",
    "read_weights",
    "scene_inputs",
    "viz_scenes",
]


def load_run_cfg(cfg: DictConfig, *, seed: bool = True) -> tuple[Path, DictConfig]:
    """Load and resolve the training run's own config.

    The config comes from ``<run_dir>/.hydra/config.yaml``, or from ``cfg.checkpoint`` itself when that
    names a slim release file (:func:`checkpoint_file`).

    Args:
        cfg: The task config; its ``vae_path`` override is written into the run config.
        seed: Also write the task's ``seed`` override into the run config.

    Returns:
        ``(run_dir, run_cfg)``.
    """
    run_dir = Path(cfg.run_dir)
    assert run_dir.is_dir(), f"run_dir not found: {run_dir}"
    slim = read_slim(checkpoint_file(run_dir, cfg.get("checkpoint", "latest.pt")))
    if slim is None:
        run_cfg = load_stored_run_cfg(run_dir / ".hydra" / "config.yaml")
    else:
        run_cfg = OmegaConf.create(slim["config"])
    OmegaConf.resolve(run_cfg)
    if cfg.get("vae_path", None) is not None:
        run_cfg.evaluate.vae_path = cfg.vae_path
    if seed and cfg.get("seed", None) is not None:
        run_cfg.seed = cfg.seed

    return run_dir, run_cfg


def checkpoint_file(run_dir: Path, checkpoint: str) -> Path:
    """Return the checkpoint to load: ``<run_dir>/checkpoints/<checkpoint>``, else ``checkpoint`` as a path.

    The second form names a slim release file; ``run_dir`` is then only where the outputs land.
    """
    in_run = run_dir / "checkpoints" / checkpoint

    return in_run if in_run.is_file() or not Path(checkpoint).is_file() else Path(checkpoint)


def read_weights(ckpt_path: Path) -> dict:
    """Load a model state dict.

    Raises:
        SystemExit: If the file is an EMA resume state (``ema_latest.pt``) rather than model weights.
    """
    assert ckpt_path.is_file(), f"checkpoint not found: {ckpt_path}"
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and any(k.startswith("ema_model.") for k in sd):
        raise SystemExit(
            f"{ckpt_path.name} is an EMA resume-state file (ema.state_dict()); use the plain "
            "EMA weights 'latest.ema.pt' (ema.ema_model) instead."
        )

    return sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd


def checkpoint_step(ckpt_path: Path) -> tuple[int, bool]:
    """Return a checkpoint's training step and whether it holds EMA weights.

    The step comes from the ``.train_state.pt`` sidecar (0 without one); ``*.ema.pt`` weights share their
    online twin's sidecar. A slim file stores its step and holds online weights.
    """
    slim = read_slim(ckpt_path)
    if slim is not None:
        return int(slim["step"]), False

    is_ema = ckpt_path.stem.endswith(".ema")
    ts_path = ckpt_path.with_name(ckpt_path.stem.removesuffix(".ema") + ".train_state.pt")
    step = int(torch.load(ts_path, map_location="cpu").get("step", 0)) if ts_path.is_file() else 0

    return step, is_ema


def load_checkpoint_sd(run_dir: Path, checkpoint: str) -> tuple[dict, int, str]:
    """Load a model state dict and name its output folder.

    Returns:
        ``(sd, step, step_dir)``; ``step_dir`` carries an ``_ema`` suffix for EMA weights so the two
        variants never overwrite each other.
    """
    ckpt_path = checkpoint_file(run_dir, checkpoint)
    sd = read_weights(ckpt_path)
    step, is_ema = checkpoint_step(ckpt_path)

    return sd, step, f"step_{step:06d}{'_ema' if is_ema else ''}"


def memory_data_cfg(run_cfg: DictConfig) -> DictConfig:
    """Return the ``data`` block of the run that trained this DiT's memory (empty without one).

    A DiT run config names only its encoded shards; the camera rig is recorded by its memory's run.
    """
    memory_ckpt = run_cfg.model.get("memory_ckpt", None)
    memory_cfg = checkpoint_cfg(str(memory_ckpt)) if memory_ckpt else None

    return memory_cfg.data if memory_cfg is not None else OmegaConf.create({})


def camera_pitch(cfg: DictConfig, data_cfg: DictConfig) -> float:
    """Return the camera pitch: the task's ``camera_pitch_deg`` when set, else the run's.

    The pose is the memory address, so a wrong tilt degrades the reads without raising an error, and a
    run config without the key does not say which tilt the run trained with (the maze camera mount is
    tilted by 5.71 deg, the Minecraft camera is level).

    Raises:
        ValueError: If neither the task nor the run config sets it.
    """
    pitch = cfg.get("camera_pitch_deg", None)
    if pitch is None:
        pitch = data_cfg.get("camera_pitch_deg", None)

    if pitch is None:
        raise ValueError(
            "no camera pitch: the run config has no data.camera_pitch_deg and camera_pitch_deg= is not set "
            "(maze: 5.71; Minecraft: 0.0)"
        )

    return float(pitch)


def viz_scenes(cfg: DictConfig, n: int) -> int:
    """Return how many of the ``n`` scored scenes get per-scene files (``viz_scenes``; null means all)."""
    viz_n = cfg.get("viz_scenes", None)

    return n if viz_n is None else min(int(viz_n), n)


def load_vae_pair(run_cfg: DictConfig, need_decoder: bool = True):
    """Load the run's VAE encoder and (when needed) decoder with the run's own latent stats.

    Loading by path alone silently falls back to the stock whitening constants, which encodes and decodes
    finetuned-VAE latents in the wrong space.

    Returns:
        ``(vae_enc, vae_dec)``; the decoder is None unless ``need_decoder``.
    """
    _vae_mean = run_cfg.evaluate.get("latent_mean", None)
    _vae_std = run_cfg.evaluate.get("latent_std", None)
    vae_enc = _get_vae_encoder(run_cfg.evaluate.get("vae_path", None), mean=_vae_mean, std=_vae_std)
    vae_dec = (
        _get_vae_decoder(run_cfg.evaluate.get("vae_path", None), mean=_vae_mean, std=_vae_std)
        if need_decoder
        else None
    )

    return vae_enc, vae_dec


def scene_inputs(sample: dict, vae_enc, device, dtype: torch.dtype):
    """Encode one raw-pixel eval scene for a rollout.

    Returns:
        ``(raw01, latents, c2w_norm, K)``: the ``(1, V, 3, H, W)`` 0-1 clip (the GT for the metrics), its
        causal VAE encode, and the frame-0-rebased cameras and intrinsics at the pixel rate (the samplers
        fold them).
    """
    raw01 = sample["image"].to(device, dtype)[None]
    latents = vae_encode(vae_enc, raw01).to(dtype)
    c2w = sample["extrinsics"][None].to(device, torch.float32)
    c2w_norm = rebase_c2w(c2w).to(dtype)  # idempotent; fp32 camera math
    K = sample["intrinsics"][None].to(device, dtype)

    return raw01, latents, c2w_norm, K


def log_eval_to_wandb(
    cfg: DictConfig,
    run_cfg: DictConfig,
    tag: str,
    wb_paths: list[tuple[int, str, Path]],
    metrics_m: dict,
    step: int,
    fps: int,
    extra: dict | None = None,
) -> str:
    """Log an eval's flushed scene videos, its FID / FVD and ``extra`` scalars to wandb.

    The videos are read back from disk (an encode failure has no mp4 to log). The project defaults to the
    training run's own; ``wandb_project`` logs the eval into another project instead.

    Returns:
        ``"<project>/<run name>"`` for the caller's log line.
    """
    import wandb

    project = cfg.get("wandb_project", None) or run_cfg.logger.project
    name = f"{run_cfg.logger.name}_eval_{tag}"
    wandb.init(project=project, name=name, reinit=True)
    log = {
        f"eval_{tag}_vis/scene{si:02d}/{vid}": wandb.Video(str(p), fps=fps, format="mp4")
        for si, vid, p in wb_paths
    }
    dist_m = metrics_m.get("curves", {}).get("gen", {}).get("distribution", {})
    log |= {f"eval_{tag}/{k}": v for k, v in dist_m.items() if v is not None}
    log |= extra or {}
    wandb.log(log, step=step)
    wandb.finish()

    return f"{project}/{name}"


def build_eval_stream(run_cfg: DictConfig, cfg: DictConfig) -> tuple[str, int, str, object, object]:
    """Build the family-dispatched lazy raw-pixel eval stream.

    The dataset family and camera rig come from the run's own data block (the maze data configs carry
    no ``dataset`` key, so its absence means maze); ``num_views`` / ``data_root`` default to the
    family's training clip length and eval split. Episodes stream one at a time
    (``split="eval_stream"``), so scoring a whole split costs constant RAM.

    Returns:
        ``(dataset, V, data_root, pitch, stream)``: the family name, clip length in pixel frames, the
        shard dir, the pitch (or ``"level"``) for the task's log line, and the iterable of per-episode
        samples.
    """
    dataset = str(run_cfg.data.get("dataset", "maze"))
    if cfg.get("num_views", None) is not None:
        V = int(cfg.num_views)
    else:
        V = 301 if dataset == "minecraft" else 401

    data_root = cfg.get("data_root", None) or (
        "data/loopcraft/eval/2048x256x256" if dataset == "minecraft" else "data/maze/raw/eval"
    )
    base = {
        "roots": [str(data_root)],
        "eval_roots": [str(data_root)],
        "num_views": V,
        "height": int(run_cfg.model.latent_h) * 8,  # Wan VAE folds 8x spatially
        "width": int(run_cfg.model.latent_w) * 8,
        "num_workers": 0,
    }
    if dataset == "minecraft":
        # The rig comes from the run's data block; the Minecraft camera is level, so there is no pitch key.
        data_cfg = OmegaConf.create(
            base
            | {
                "eye_height": float(run_cfg.data.get("eye_height", 1.62)),
                "fov_vertical_deg": float(run_cfg.data.get("fov_vertical_deg", 70.0)),
            }
        )
        _, stream, _ = build_minecraft_pixel_dataloaders(
            data_cfg, seed=int(run_cfg.seed), train_batch_size=1, split="eval_stream"
        )
    else:
        data_cfg = OmegaConf.create(
            base
            | {
                "eye_height": float(run_cfg.data.get("eye_height", 0.45)),
                "fov_vertical_deg": float(run_cfg.data.get("fov_vertical_deg", 80.0)),
                "camera_pitch_deg": camera_pitch(cfg, run_cfg.data),
            }
        )
        _, stream, _ = build_maze_pixel_dataloaders(
            data_cfg, seed=int(run_cfg.seed), train_batch_size=1, split="eval_stream"
        )

    return dataset, V, str(data_root), data_cfg.get("camera_pitch_deg", "level"), stream
