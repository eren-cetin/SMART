"""Optimizer and parameter-group setup shared by the trainers.

Buckets, each with its own ``lr`` and ``weight_decay``:

* ``main``: everything not claimed below. Base lr, configured weight decay.
* ``no_wd``: params flagged ``_no_weight_decay`` (norm scales, the decay scalars ``A_log`` / ``dt_bias``,
  ...). Base lr, no weight decay.
* ``anchor``: params under an ``anchor_router`` submodule. LR scaled by ``cfg.train.anchor_lr_mult``,
  no weight decay.
* ``sem_encoder``: params under a ``sem_encoder`` submodule. LR scaled by ``cfg.train.sem_lr_mult``.
* ``blocks`` (``cfg.train.blocks_lr_mult``, the SlotMemory layer stack) and ``pool``
  (``cfg.train.pooler_lr_mult``, the pooler / detokenizer / address pooler) exist only at a mult other
  than 1.0; otherwise their params stay in ``main``, so the group layout, and with it a resumed optimizer
  state, is unchanged.

Each group carries ``lr_mult`` so the schedule can scale the buckets independently.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn


def build_optimizer(model: nn.Module, cfg: DictConfig, is_main: bool = False) -> torch.optim.Optimizer:
    """Build the AdamW optimizer with the param-group buckets of the module docstring.

    Buckets are decided by parameter name and the ``_no_weight_decay`` flag the models attach.
    Params with ``requires_grad=False`` are skipped.

    Args:
        model: The (DDP-unwrapped) model whose parameters to bucket.
        cfg: Hydra config. Reads ``cfg.train.{lr, weight_decay, betas}`` and the optional
            ``anchor_lr_mult`` / ``sem_lr_mult`` / ``blocks_lr_mult`` / ``pooler_lr_mult``.
        is_main: Print a one-line bucket summary.

    Returns:
        The optimizer; each group carries ``name``, ``params``, ``lr``, ``weight_decay`` and ``lr_mult``.
        Empty buckets other than ``main`` are dropped.
    """
    anchor_lr_mult = cfg.train.get("anchor_lr_mult", 1.0)
    base_lr = cfg.train.lr
    weight_decay = cfg.train.weight_decay

    sem_lr_mult = cfg.train.get("sem_lr_mult", 1.0)
    blocks_lr_mult = cfg.train.get("blocks_lr_mult", 1.0)
    pooler_lr_mult = cfg.train.get("pooler_lr_mult", 1.0)

    anchor_params, no_wd_params, sem_params, main_params = [], [], [], []
    blocks_params, pool_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if "anchor_router." in name:
            anchor_params.append(p)
        elif "sem_encoder." in name:
            sem_params.append(p)
        elif getattr(p, "_no_weight_decay", False):
            no_wd_params.append(p)
        elif blocks_lr_mult != 1.0 and name.startswith("blocks."):
            blocks_params.append(p)
        elif pooler_lr_mult != 1.0 and name.startswith(("pooler.", "detok.", "addr_pooler.")):
            pool_params.append(p)
        else:
            main_params.append(p)

    param_groups: list[dict] = [
        {"name": "main", "params": main_params, "lr": base_lr, "weight_decay": weight_decay, "lr_mult": 1.0}
    ]
    if no_wd_params:
        param_groups.append(
            {"name": "no_wd", "params": no_wd_params, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0}
        )
    if sem_params:
        param_groups.append(
            {
                "name": "sem_encoder",
                "params": sem_params,
                "lr": base_lr * sem_lr_mult,
                "weight_decay": weight_decay,
                "lr_mult": sem_lr_mult,
            }
        )
    if anchor_params:
        param_groups.append(
            {
                "name": "anchor",
                "params": anchor_params,
                "lr": base_lr * anchor_lr_mult,
                "weight_decay": 0.0,
                "lr_mult": anchor_lr_mult,
            }
        )
    if blocks_params:
        param_groups.append(
            {
                "name": "blocks",
                "params": blocks_params,
                "lr": base_lr * blocks_lr_mult,
                "weight_decay": weight_decay,
                "lr_mult": blocks_lr_mult,
            }
        )
    if pool_params:
        param_groups.append(
            {
                "name": "pool",
                "params": pool_params,
                "lr": base_lr * pooler_lr_mult,
                "weight_decay": weight_decay,
                "lr_mult": pooler_lr_mult,
            }
        )

    if is_main:
        print(
            f"optim groups: main={len(main_params)} no_wd={len(no_wd_params)} "
            f"anchor={len(anchor_params)} sem_encoder={len(sem_params)} "
            f"blocks={len(blocks_params)} pool={len(pool_params)} "
            f"anchor_lr_mult={anchor_lr_mult} sem_lr_mult={sem_lr_mult} "
            f"blocks_lr_mult={blocks_lr_mult} pooler_lr_mult={pooler_lr_mult}"
        )

    return torch.optim.AdamW(param_groups, betas=tuple(cfg.train.betas))


def param_breakdown(model: torch.nn.Module) -> dict[str, int]:
    """Count parameters per top-level component (``blocks``, ``head``, ...), largest first, plus ``total``."""
    counts: dict[str, int] = {}
    for name, p in model.named_parameters():
        top = name.split(".", 1)[0]
        counts[top] = counts.get(top, 0) + p.numel()
    return {"total": sum(counts.values()), **dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))}
