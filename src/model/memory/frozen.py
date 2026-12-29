"""Load a trained memory as a frozen sub-module of a DiT.

``cfg.model.memory_ckpt`` supplies three things: the memory's architecture config, the confidence-loss
constants its confidence head was trained with, and the weights, loaded strictly and frozen.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from src.model.memory import build_memory
from src.utils.checkpoint import checkpoint_cfg


def resolve_memory_cfg(mcfg: DictConfig) -> DictConfig:
    """Resolve the frozen memory's architecture config.

    When ``mcfg.memory_ckpt`` is set, the architecture is read from the checkpoint's run config (the
    ``model`` group of a slim file's config or of ``<run>/.hydra/config.yaml``), so the DiT always builds
    a memory matching the checkpoint. Falls back to an inline ``mcfg.ssm`` when no checkpoint is given
    (a randomly initialized memory).
    """
    ckpt = mcfg.get("memory_ckpt", None)
    if ckpt is not None:
        # A slim file carries its config; a run-dir file reads <run>/.hydra/config.yaml.
        run_cfg = checkpoint_cfg(str(ckpt))
        assert run_cfg is not None, f"memory_ckpt is neither a slim checkpoint nor inside a run dir: {ckpt}"
        return run_cfg.model

    assert mcfg.get("ssm", None) is not None, "need either model.memory_ckpt or an inline model.ssm"
    return mcfg.ssm


def resolve_conf_calibration(mcfg: DictConfig) -> tuple[float, float]:
    """Resolve the memory's confidence-loss ``(alpha, err_floor)`` that the trust label is calibrated to.

    As in :func:`resolve_memory_cfg`, the numbers come from the memory's own run config when
    ``memory_ckpt`` is set, because the confidence head converged under those values
    (``conf* = alpha / (err + floor)``). An explicit ``conf_cond.conf_alpha`` takes precedence, for a
    deliberate recalibration, but warns on a mismatch. The floor defaults to 0.0.
    """
    cc = mcfg.get("conf_cond", None)
    explicit = cc.get("conf_alpha", None) if cc is not None else None
    ssm_alpha, ssm_floor = None, 0.0
    ckpt = mcfg.get("memory_ckpt", None)

    if ckpt is not None:
        run_cfg = checkpoint_cfg(str(ckpt))
        if run_cfg is not None:
            ssm_train = run_cfg.get("train", {})
            ssm_alpha = ssm_train.get("conf_alpha", None)
            ssm_floor = float(ssm_train.get("conf_err_floor", 0.0) or 0.0)

    if explicit is not None:
        if ssm_alpha is not None and abs(float(explicit) - float(ssm_alpha)) > 1e-9:
            print(
                f"[memory] WARNING: conf_cond.conf_alpha={explicit} != the memory run's "
                f"train.conf_alpha={ssm_alpha}; the tau label is miscalibrated unless deliberate"
            )
        return float(explicit), ssm_floor

    assert ssm_alpha is not None, "conf_cond.conf_alpha is unset and no memory run config to read it from"
    return float(ssm_alpha), ssm_floor


def load_memory_state(memory: nn.Module, ckpt) -> None:
    """Strict-load a memory checkpoint (a raw state_dict, or one wrapped under ``"model"``)."""
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    memory.load_state_dict(sd, strict=True)


def freeze(memory: nn.Module) -> nn.Module:
    """Put a memory in eval mode with no gradients and return it."""
    memory.eval()
    memory.requires_grad_(False)
    return memory


def draft_chunk(
    ssm: nn.Module,
    latents: Tensor,
    c2w_norm: Tensor,
    K: Tensor,
    s: int,
    num_gen: int,
    want_conf: bool,
    use_chunk: bool = True,
    write_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Prefill the memory with ``[0, s)`` and draft the frames ``[s, s + num_gen)`` from that state.

    Strictly causal: the draft depends only on the memory of frames before ``s`` (and the cameras),
    so the frames it predicts need not exist, which is the deployment situation. A pose-addressed
    memory reads the target poses write-free.

    Args:
        ssm: The frozen memory (:class:`SlotMemory`).
        latents: ``(B, window, C, H, W)`` clean latents; only ``[0, s)`` is written.
        c2w_norm: ``(B, window, 4, 4)`` frame-0-rebased cameras for the whole window.
        K: ``(B, window, 3, 3)`` intrinsics.
        s: The boundary; the memory covers ``[0, s)``.
        num_gen: Frames to draft, starting at ``s``.
        want_conf: Also return the per-cell confidence map.
        use_chunk: Use the parallel ``chunk_gsa`` kernel rather than ``fused_recurrent_gsa``. The two
            differ numerically, so training and rollout must use the same value.
        write_mask: ``(B, s)`` bool selecting which memory frames are committed; False frames are neither
            written nor decayed.

    Returns:
        ``(coarse, conf)``: ``(B, num_gen, C, H, W)`` and ``(B, num_gen, H, W)`` or None.
    """
    read_frames = torch.arange(s, s + num_gen, device=latents.device)
    from src.model.memory.slot.coarse import ssm_coarse_chunk  # lazy: pulls the fla stack

    out = ssm_coarse_chunk(
        ssm,
        latents[:, :s],
        c2w_norm,
        K,
        read_frames,
        return_conf=want_conf,
        use_chunk=use_chunk,
        write_mask=write_mask,
    )
    return out if want_conf else (out, None)


def load_frozen_memory(cfg: DictConfig, device, dtype: torch.dtype) -> nn.Module:
    """Build the memory named by ``cfg.model.memory_ckpt``, strict-load it, freeze it and move it.

    The memory takes no gradients, so callers keep it outside the DiT (and its DDP wrapper). ``dtype`` is
    the compute dtype; with no optimizer state the memory can stay in bf16.
    """
    ckpt = cfg.model.get("memory_ckpt", None)
    assert ckpt is not None, (
        "the memory-conditioned DiT needs model.memory_ckpt; there is no memory without it"
    )
    memory = build_memory(resolve_memory_cfg(cfg.model))
    load_memory_state(memory, ckpt)
    return freeze(memory).to(device, dtype)
