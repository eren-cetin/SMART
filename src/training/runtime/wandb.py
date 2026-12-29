"""Wandb run setup shared by the trainers.

Rank 0 only: non-main ranks get ``None`` back and must not call ``wandb.log``.
"""

from __future__ import annotations

from pathlib import Path

import wandb
from omegaconf import DictConfig, OmegaConf
from torch import nn


def build_wandb(
    cfg: DictConfig,
    model: nn.Module,
    out_dir: Path,
    resume_run_id: object,
    is_main: bool,
    n_params: dict | None = None,
) -> str | None:
    """Initialize the wandb run and attach ``wandb.watch`` to ``model``.

    Args:
        cfg: Hydra config. Reads ``cfg.logger.{project, name, mode, watch_interval, tags}``; the full
            resolved config is stored as the run's config.
        model: The DDP-unwrapped model, the target of ``wandb.watch``.
        out_dir: Hydra run directory; wandb keeps its local logs under ``<out_dir>/wandb``.
        resume_run_id: The wandb run to continue, so a resumed training shares one curve; None starts a
            fresh run.
        is_main: Non-main ranks do nothing and get None back.
        n_params: Per-component parameter counts for ``wandb.config["n_params"]``; None logs the total.

    Returns:
        The wandb run id on the main rank, None elsewhere.
    """
    if not is_main:
        return None

    wandb_kwargs: dict = {
        "project": cfg.logger.project,
        "name": cfg.logger.name,
        "mode": cfg.logger.mode,
        "dir": str(out_dir),
        "config": {
            **OmegaConf.to_container(cfg, resolve=True),
            "n_params": n_params if n_params is not None else int(sum(p.numel() for p in model.parameters())),
        },
    }

    # Optional run tags (logger.tags=[a,b]) for filtering runs in the dashboard.
    tags = cfg.logger.get("tags", None)
    if tags:
        wandb_kwargs["tags"] = [str(t) for t in OmegaConf.to_container(tags, resolve=True)]

    if resume_run_id:
        wandb_kwargs.update(id=resume_run_id, resume="allow")

    run = wandb.init(**wandb_kwargs)
    wandb.watch(model, log="all", log_freq=cfg.logger.watch_interval, log_graph=False)
    return getattr(run, "id", None)
