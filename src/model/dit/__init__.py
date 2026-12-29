"""Diffusion transformers and their builders.

``DiTBidir`` / ``DiTBidirPRoPE`` (bidirectional pretraining), ``DiTCausal`` (the teacher-forced causal
baseline), ``MemoryDiT`` (the memory-conditioned maze DiT) and ``MilliVidDiTI2V`` (the Minecraft DiT).

``MemoryDiT`` holds the slot memory as a frozen sub-module under ``self.ssm``; that name is a
state-dict prefix the eval's arch detection and the pretraining graft key on.
"""

import torch
from omegaconf import DictConfig

from src.model.memory.frozen import freeze, load_memory_state

from .base.millivid import MilliVidDiTI2V
from .dit_bidir import DiTBidir
from .dit_bidir_prope import DiTBidirPRoPE
from .dit_causal import DiTCausal
from .dit_memory import MemoryDiT

__all__ = [
    "DIT_ARCHS",
    "DiTBidir",
    "DiTBidirPRoPE",
    "DiTCausal",
    "MilliVidDiTI2V",
    "MemoryDiT",
    "build_dit",
    "build_dit_bidir",
    "build_dit_bidir_prope",
    "build_dit_causal",
    "build_minecraft_dit",
    "build_memory_dit",
]

DIT_ARCHS = (
    "memory_dit",
    "bidir",
    "bidir_prope",
    "causal",
    "minecraft_dit",
)


def build_dit(cfg: DictConfig, arch: str | None = None) -> torch.nn.Module:
    """Build the diffusion model named by ``cfg.model.arch``.

    Args:
        cfg: The full Hydra config, not the ``model`` block.
        arch: Override for ``cfg.model.arch``, e.g. the arch an eval resolved from the
            checkpoint keys.

    Returns:
        The constructed model.

    Raises:
        ValueError: If ``arch`` names an unknown model.
    """
    arch = str(arch if arch is not None else cfg.model.get("arch", "raven"))
    if arch not in _BUILDERS:
        raise ValueError(f"model.arch must be one of {sorted(DIT_ARCHS)}, got {arch!r}")

    return _BUILDERS[arch](cfg)


def build_memory_dit(cfg: DictConfig) -> MemoryDiT:
    """Build :class:`MemoryDiT` from scratch, then load and freeze its memory."""
    return _load_and_freeze_memory(MemoryDiT(cfg), cfg)


def _load_and_freeze_memory(model: torch.nn.Module, cfg: DictConfig) -> torch.nn.Module:
    """Load ``cfg.model.memory_ckpt`` into ``model.ssm`` (strict) and freeze it.

    A null ``memory_ckpt`` leaves the memory, built from the inline ``model.ssm`` block, at its random
    init; ``train.freeze_memory: false`` keeps it trainable.
    """
    memory_ckpt = cfg.model.get("memory_ckpt", None)
    if memory_ckpt is not None:
        load_memory_state(model.ssm, memory_ckpt)

    if bool(cfg.get("train", {}).get("freeze_memory", True)):
        freeze(model.ssm)

    return model


def build_minecraft_dit(cfg: DictConfig) -> MilliVidDiTI2V:
    """Build :class:`MilliVidDiTI2V`, optionally warm-started from a released MilliVid checkpoint.

    ``cfg.model.millivid_ckpt`` points at a released ``.ckpt``; see
    :meth:`MilliVidDiTI2V.load_millivid_checkpoint` for which donors transfer.

    Args:
        cfg: Hydra config; see :class:`MilliVidDiTI2V`, plus the optional ``cfg.model.millivid_ckpt``.

    Returns:
        The constructed model.
    """
    # `model.memory_ckpt` may be set here: the Minecraft trainer holds the memory as a separate frozen
    # module outside the DDP wrapper.
    model = MilliVidDiTI2V(cfg)

    donor = cfg.model.get("millivid_ckpt", None)
    if donor is not None:
        report = model.load_millivid_checkpoint(donor)
        loaded, adapted = len(report["loaded"]), report["adapted"]
        print(
            f"[minecraft_dit] warm start from {donor}\n"
            f"  loaded {loaded}\tadapted {adapted}\t"
            f"skipped {report['skipped']}\tmissing {report['missing']}"
        )
        assert not report["missing"], (
            f"tensors absent from the donor would stay at init: {report['missing']}. Check "
            "model.model_size / available_num_levels / latent_channels against the checkpoint."
        )

    return model


def _build_memoryless(cls: type, cfg: DictConfig) -> torch.nn.Module:
    """Build a memoryless DiT from scratch; refuse a ``model.memory_ckpt`` it would ignore."""
    assert cfg.model.get("memory_ckpt", None) is None, (
        f"{cls.__name__} has no memory; set model.memory_ckpt=null (a memory checkpoint was passed)"
    )
    return cls(cfg)


def build_dit_bidir(cfg: DictConfig) -> DiTBidir:
    """Build :class:`DiTBidir`; ``src/utils/graft_dit_into_full.py`` grafts its weights into ``MemoryDiT``."""
    return _build_memoryless(DiTBidir, cfg)


def build_dit_bidir_prope(cfg: DictConfig) -> DiTBidirPRoPE:
    """Build :class:`DiTBidirPRoPE`; not warm-startable from a plain ``DiTBidir`` checkpoint."""
    return _build_memoryless(DiTBidirPRoPE, cfg)


def build_dit_causal(cfg: DictConfig) -> DiTCausal:
    """Build :class:`DiTCausal`; the warm start from pretraining lives in ``train_dit_causal``."""
    return _build_memoryless(DiTCausal, cfg)


_BUILDERS = {
    "memory_dit": build_memory_dit,
    "bidir": build_dit_bidir,
    "bidir_prope": build_dit_bidir_prope,
    "causal": build_dit_causal,
    "minecraft_dit": build_minecraft_dit,
}
