"""Read run configs saved under earlier key and architecture names.

The released checkpoints keep older arch strings and keys in ``<run>/.hydra/config.yaml``. Every reader of
a stored run config loads it through :func:`load_stored_run_cfg`, so the rest of the code sees the current
names only.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

__all__ = ["LEGACY_ARCHS", "LEGACY_KEYS", "load_stored_run_cfg", "upgrade_run_cfg"]

# Old ``model.arch`` value -> current one.
LEGACY_ARCHS = {
    "raven": "slot",
    "raven_i2v": "memory_dit",
    "millivid_i2v": "minecraft_dit",
}

# (config group, old key, current key).
LEGACY_KEYS = (
    ("model", "ssm_ckpt", "memory_ckpt"),
    ("train", "freeze_ssm", "freeze_memory"),
)


def upgrade_run_cfg(cfg: DictConfig) -> DictConfig:
    """Rename the old keys and arch strings of a full run config in place.

    Values move unresolved, so an interpolated checkpoint path stays an interpolation. A config already
    on the current names is returned unchanged.

    Args:
        cfg: The full run config (the ``model`` / ``train`` groups at the top level).

    Returns:
        ``cfg``.
    """
    for group_name, old, new in LEGACY_KEYS:
        group = cfg.get(group_name, None)
        if group is not None and old in group and new not in group:
            group[new] = OmegaConf.to_container(OmegaConf.masked_copy(group, [old]), resolve=False)[old]
            del group[old]

    model = cfg.get("model", None)
    if model is not None and "arch" in model:
        model.arch = LEGACY_ARCHS.get(str(model.arch), model.arch)

    return cfg


def load_stored_run_cfg(path: str | Path) -> DictConfig:
    """Load a run's saved ``.hydra/config.yaml`` on the current names."""
    return upgrade_run_cfg(OmegaConf.load(path))
