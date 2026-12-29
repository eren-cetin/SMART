"""The slot memory (:class:`SlotMemory`) and its builder."""

from omegaconf import DictConfig

from .slot_memory import SlotMemory

__all__ = ["SlotMemory", "build_slot"]


def build_slot(cfg: DictConfig) -> SlotMemory:
    """Build a :class:`SlotMemory` from the ``model`` config block."""
    return SlotMemory(cfg)
