"""MilliVid's optimizer and LR schedule, shared by the two MilliVid-backbone trainers."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn
from torch.optim import AdamW, Optimizer

try:  # torch.optim.Muon landed in torch 2.9.
    from torch.optim import Muon
except ImportError:
    Muon = None


class MuonAdamW(Optimizer):
    """Muon on 2-D linear weights, AdamW on everything else, stepped together.

    Ported from ``src/external/millivid/source/optimizer.py``. ``param_groups`` is the concatenation
    of both children's, so the trainer's per-step LR assignment and this repo's checkpoint helpers
    work unchanged.

    Args:
        muon: The Muon optimizer over the 2-D ``nn.Linear`` weights.
        adamw: The AdamW optimizer over everything else.
    """

    def __init__(self, muon: Muon, adamw: AdamW) -> None:
        self.muon = muon
        self.adamw = adamw
        super().__init__(self.muon.param_groups + self.adamw.param_groups, {})

    @torch.no_grad()
    def step(self, closure: None = None) -> None:
        """Step both children."""
        assert closure is None
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = False) -> None:
        """Zero both children's grads."""
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        """Return both children's states under ``muon`` / ``adamw``."""
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore both children's states."""
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])


def build_millivid_optimizer(model: nn.Module, cfg: DictConfig, is_main: bool = False) -> Optimizer:
    """Build the optimizer named by ``cfg.train.optimizer``, defaulting to MilliVid's.

    ``muon_adamw`` reproduces upstream's split: Muon takes every 2-D tensor owned by an ``nn.Linear``
    (attention qkv/proj, the MLP, both adaLN projections, ``patchify``, the read-out); biases, norms and
    the embedding tables go to AdamW. Both get the same LR and weight decay; Muon's
    ``adjust_lr_fn="match_rms_adamw"`` makes one LR meaningful for both.

    ``cfg.train.graft_lr_mult`` (default 1.0 = upstream) moves ``patchify`` into its own group with an
    ``lr_mult``, for warm starts where that tensor is the only one holding new parameters.

    Args:
        model: The (DDP-unwrapped) model.
        cfg: Hydra config. Reads ``cfg.train.optimizer``, ``lr``, ``weight_decay``,
            ``graft_lr_mult`` and, for ``adamw``, ``betas``.
        is_main: When True, print a one-line split summary.

    Returns:
        The optimizer.

    Raises:
        ValueError: If ``cfg.train.optimizer`` is neither ``muon_adamw`` nor ``adamw``.
    """
    variant = str(cfg.train.get("optimizer", "muon_adamw"))
    lr = float(cfg.train.lr)
    weight_decay = float(cfg.train.weight_decay)

    if variant == "adamw":
        betas = tuple(float(b) for b in cfg.train.get("betas", (0.9, 0.95)))
        # Same graft split as the muon_adamw branch below: the widened patchify rides its own
        # group tagged lr_mult, which the train loop folds into the schedule every step.
        graft_lr_mult = float(cfg.train.get("graft_lr_mult", 1.0))
        rest, graft = [], []
        for mod_name, module in model.named_modules():
            is_graft = graft_lr_mult != 1.0 and mod_name.split(".")[-1] in ("patchify",)
            for p in module.parameters(recurse=False):
                if p.requires_grad:
                    (graft if is_graft else rest).append(p)
        groups: list[dict] = [{"params": rest}]
        if graft:
            groups.append({"params": graft, "lr": lr * graft_lr_mult, "lr_mult": graft_lr_mult})
        if is_main:
            print(
                f"[millivid] AdamW lr={lr:.2e} wd={weight_decay} betas={betas} graft_mult={graft_lr_mult:g}"
            )
        return AdamW(groups, lr=lr, weight_decay=weight_decay, betas=betas)

    if variant != "muon_adamw":
        raise ValueError(f"train.optimizer must be 'muon_adamw' | 'adamw', got {variant!r}")

    # The multiplier lifts the whole patchify tensor, pretrained latent columns included: a per-column LR
    # would need a custom optimizer.
    graft_lr_mult = float(cfg.train.get("graft_lr_mult", 1.0))
    graft_names = ("patchify",)

    muon_params, other_params, muon_graft, other_graft = [], [], [], []
    for mod_name, module in model.named_modules():
        is_graft = graft_lr_mult != 1.0 and mod_name.split(".")[-1] in graft_names
        for p in module.parameters(recurse=False):
            if not p.requires_grad:
                continue

            if isinstance(module, nn.Linear) and p.ndim == 2:
                (muon_graft if is_graft else muon_params).append(p)
            else:
                (other_graft if is_graft else other_params).append(p)

    if is_main:
        n_muon = sum(p.numel() for p in muon_params + muon_graft)
        n_other = sum(p.numel() for p in other_params + other_graft)
        graft = (
            ""
            if graft_lr_mult == 1.0
            else f"\tgraft {len(muon_graft) + len(other_graft)} tensors x lr {graft_lr_mult:g}"
        )
        print(
            f"[millivid] MuonAdamW lr={lr:.2e} wd={weight_decay}\t"
            f"muon {len(muon_params) + len(muon_graft)} tensors / {n_muon / 1e6:.2f}M\t"
            f"adamw {len(other_params) + len(other_graft)} tensors / {n_other / 1e6:.2f}M{graft}"
        )

    muon_groups: list[dict] = [{"params": muon_params}]
    adamw_groups: list[dict] = [{"params": other_params}]
    if muon_graft:
        muon_groups.append({"params": muon_graft, "lr_mult": graft_lr_mult})
    if other_graft:
        adamw_groups.append({"params": other_graft, "lr_mult": graft_lr_mult})

    assert Muon is not None, "torch.optim.Muon unavailable on this torch (< 2.9); set train.optimizer=adamw"
    return MuonAdamW(
        Muon(muon_groups, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"),
        AdamW(adamw_groups, lr=lr, weight_decay=weight_decay),
    )


def millivid_lr_factor(step: int, warmup: int) -> float:
    """Return upstream's LR factor: linear warmup to 1.0, then flat (``min(s / warmup_steps, 1.0)``).

    It never decays; use ``lr_schedule: cosine`` for a decay inside a bounded budget.
    """
    return min(step / max(1, warmup), 1.0)
