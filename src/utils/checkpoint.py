"""Read a model checkpoint: a slim release file, or a file of a trainer run dir.

A slim file is one self-describing dict, ``{"format": FORMAT, "model": <state dict>, "config": <resolved run
config>, "step": int, "source": str}``, holding tensors and builtins only. A run-dir file is
``<run>/checkpoints/<name>.pt`` (a state dict) with its config in ``<run>/.hydra/config.yaml`` and its step in
the ``<name>.train_state.pt`` sidecar.
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from src.configuration.legacy import load_stored_run_cfg

__all__ = ["FORMAT", "checkpoint_cfg", "load_checkpoint", "read_slim"]

FORMAT = "smart-checkpoint-v1"


def _run_cfg_path(path: str | Path) -> Path:
    """Return ``<run>/.hydra/config.yaml`` for ``<run>/checkpoints/<name>.pt``."""
    return Path(path).absolute().parent.parent / ".hydra" / "config.yaml"


def read_slim(path: str | Path) -> dict | None:
    """Return the slim checkpoint at ``path``, or None for a run-dir file or a missing one.

    The tensors are memory-mapped, so reading only the config or the step costs no weight I/O. A file with
    a run config next to it is never opened.
    """
    path = Path(path)
    if not path.is_file() or _run_cfg_path(path).is_file():
        return None
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    return obj if isinstance(obj, dict) and obj.get("format") == FORMAT else None


def checkpoint_cfg(path: str | Path) -> DictConfig | None:
    """Return the config of the run that wrote a checkpoint, on the current names (None when unknown)."""
    slim = read_slim(path)
    if slim is not None:
        return OmegaConf.create(slim["config"])
    run_cfg = _run_cfg_path(path)

    return load_stored_run_cfg(run_cfg) if run_cfg.is_file() else None


def load_checkpoint(path: str | Path) -> tuple[dict, DictConfig | None, int]:
    """Load a slim or run-dir checkpoint.

    Returns:
        ``(state_dict, cfg, step)``: the online weights under their original keys, the run config (None for
        a bare state dict with no run config) and the training step (0 without a sidecar).
    """
    slim = read_slim(path)
    if slim is not None:
        return slim["model"], OmegaConf.create(slim["config"]), int(slim["step"])

    path = Path(path)
    sd = torch.load(path, map_location="cpu")
    ts_path = path.with_name(path.stem.removesuffix(".ema") + ".train_state.pt")
    step = int(torch.load(ts_path, map_location="cpu").get("step", 0)) if ts_path.is_file() else 0

    return sd, checkpoint_cfg(path), step
