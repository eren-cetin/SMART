"""Memory models, selected by ``model.arch`` (currently only ``slot``, the slot memory).

The slot stack is imported inside :func:`get_memory_arch`, so importing this package does not pull
``fla``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from omegaconf import DictConfig
from torch import nn

__all__ = ["MEMORY_ARCHS", "MemoryArch", "build_memory", "get_memory_arch"]

MEMORY_ARCHS = ("slot",)


@dataclass(frozen=True)
class MemoryArch:
    """The entry points a memory architecture provides.

    "Coarse" names the memory's draft: the latents it reads back for a set of query frames.

    Attributes:
        build: ``model_cfg -> nn.Module``.
        coarse_full_context: Non-causal read: write the whole clip, then read every frame write-free.
        coarse_chunk: Causal boundary read: write ``[0, s)``, then read ``read_frames`` write-free.
        coarse_latents: Per-chunk causal training draft for the DiT (every chunk read from its own
            boundary state in one call); None for memories that cannot draft for it.
    """

    build: Callable[[DictConfig], nn.Module]
    coarse_full_context: Callable[..., object]
    coarse_chunk: Callable[..., object]
    coarse_latents: Callable[..., object] | None = None


def get_memory_arch(model_cfg: DictConfig) -> MemoryArch:
    """Resolve ``model_cfg.arch`` (default ``"slot"``) to its :class:`MemoryArch`.

    Raises:
        ValueError: If ``arch`` names an unknown memory.
    """
    arch = str(model_cfg.get("arch", "slot"))
    if arch == "slot":
        from .slot import build_slot
        from .slot.coarse import ssm_coarse_chunk, ssm_coarse_full_context, ssm_coarse_latents

        return MemoryArch(build_slot, ssm_coarse_full_context, ssm_coarse_chunk, ssm_coarse_latents)

    raise ValueError(f"model.arch must be one of {sorted(MEMORY_ARCHS)}, got {arch!r}")


def build_memory(model_cfg: DictConfig) -> nn.Module:
    """Build the memory model named by ``model_cfg.arch`` (default ``"slot"``)."""
    return get_memory_arch(model_cfg).build(model_cfg)
