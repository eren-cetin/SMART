"""Dataloader batch -> model inputs, for every trainer and eval.

One function per model family, since each reads a different part of the batch: the memories take frames
and cameras, the Wan-style DiTs latents and cameras, MilliVid's DiT latents and actions, and the
Minecraft DiT all four. Cameras are frame-0 rebased in fp32 (a bf16 inverse is unstable).
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.data.camera_geometry import rebase_c2w
from src.model.dit.base.millivid.action_encoder import ACTION_CHANNELS

# Tokens per forward of every MilliVid-backbone model. At 256 tokens per frame this is 15 frames, the
# value `data.clip_frames` should take.
MILLIVID_TOKEN_BUDGET = 3840


def scene_batch(sample: dict) -> dict:
    """Return one dataset sample as a batch of one: tensors get a batch axis, other values a list."""
    return {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in sample.items()}


def memory_inputs(batch: dict, device, dtype: torch.dtype, cam_fp32: bool = False):
    """Pull ``(frames, c2w_norm, K)`` for a memory model from a latent or a pixel batch.

    ``frames`` ``(B, T, C, H, W)`` is ``latents`` or the 0-1 RGB ``image``; the cameras come from ``c2w``
    or ``extrinsics``. ``cam_fp32`` keeps the cameras in fp32 instead of casting them to ``dtype``.
    """
    frames = batch["latents"] if "latents" in batch else batch["image"]
    K = batch["intrinsics"].to(device, torch.float32)
    c2w_norm = rebased_c2w_fp32(batch, device)
    if cam_fp32:
        return frames.to(device, dtype), c2w_norm, K

    return frames.to(device, dtype), c2w_norm.to(dtype), K.to(dtype)


def rebased_c2w_fp32(batch: dict, device) -> Tensor:
    """Return the frame-0-rebased input-rate ``c2w`` ``(B, PT, 4, 4)`` in fp32.

    The address pose targets need full precision: bf16 rounding is on the order of the error being
    measured.
    """
    c2w = (batch["c2w"] if "c2w" in batch else batch["extrinsics"]).to(device, torch.float32)
    return rebase_c2w(c2w)


def dit_inputs(batch: dict, device, dtype: torch.dtype, cam_fp32: bool = False):
    """Pull ``(latents, c2w_norm, K)`` for a Wan-style DiT from a latent batch.

    ``cam_fp32`` keeps the cameras in fp32 (exact pose addresses) instead of casting them to ``dtype``.
    """
    latents = batch["latents"]
    K = batch["intrinsics"].to(device, torch.float32)
    c2w = batch["c2w"].to(device, torch.float32)
    c2w_norm = rebase_c2w(c2w)
    if cam_fp32:
        return latents.to(device, dtype), c2w_norm, K

    return latents.to(device, dtype), c2w_norm.to(dtype), K.to(dtype)


def millivid_inputs(batch: dict, device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Pull ``(latents, actions)`` for MilliVid's DiT, which has no camera.

    LoopCraft stores ``action`` as a ``(T, 3)`` one-hot whose ``argmax`` is upstream's index (0 forward,
    1 turn left, 2 turn right; frame 0 is class 0). A dataset with another action vocabulary would train
    silently wrong.

    Args:
        batch: Carries ``latents`` ``(B, T, C, H, W)`` and ``action`` ``(B, T, num_classes)`` one-hot or
            ``(B, T)`` indices.
        device: Target device.
        dtype: Compute dtype of the latents.

    Returns:
        ``(latents, actions)``, ``actions`` ``(B, T, ACTION_CHANNELS)`` fp32 with the index in column 0.

    Raises:
        KeyError: If the batch has no ``action`` entry.
    """
    latents = batch["latents"].to(device, dtype)
    if "action" not in batch:
        raise KeyError(
            "batch has no 'action'; this model conditions on MilliVid's action embedding. "
            "Re-encode the dataset with action.npy, or point data at loopcraft_millivid_601."
        )

    raw = batch["action"].to(device)
    index = raw.argmax(dim=-1) if raw.ndim == 3 else raw
    actions = latents.new_zeros(*index.shape, ACTION_CHANNELS, dtype=torch.float32)
    actions[..., 0] = index.float()
    return latents, actions


def stage_b_inputs(batch: dict, device, dtype: torch.dtype):
    """Pull ``(latents, actions, c2w_norm, K)`` of the full window for the Minecraft DiT.

    As :func:`millivid_inputs`, plus the fp32 cameras the geometry-addressed memory is read with.

    Raises:
        KeyError: If the batch has no ``action`` entry.
    """
    latents = batch["latents"].to(device, dtype)
    if "action" not in batch:
        raise KeyError(
            "batch has no 'action'; this model conditions on MilliVid's action embedding. "
            "Point data at loopcraft_millivid_601."
        )

    raw = batch["action"].to(device)
    index = raw.argmax(dim=-1) if raw.ndim == 3 else raw
    actions = latents.new_zeros(*index.shape, ACTION_CHANNELS, dtype=torch.float32)
    actions[..., 0] = index.float()

    K = batch["intrinsics"].to(device, torch.float32)
    c2w = batch["c2w"].to(device, torch.float32)
    c2w_norm = rebase_c2w(c2w)
    return latents, actions, c2w_norm, K


def sample_start(window: int, num_ctx: int, num_gen: int, device, generator=None) -> int:
    """Draw one generation boundary ``s`` per batch, uniform over ``[num_ctx, window - num_gen]``.

    One ``s`` for the whole batch: the memory's chunk read batches its recurrence over a common prefill
    length. The range is not capped at MilliVid's 255-frame reach, because the memory must be read under
    the long write histories that inference rollouts produce.

    Args:
        window: Frames in the loaded latent window.
        num_ctx: Clean context frames the DiT needs before ``s``.
        num_gen: Generation frames whose ground truth must exist.
        device: Device of the draw.
        generator: Optional RNG, so an eval can pick a deterministic boundary.

    Returns:
        The boundary ``s``.
    """
    lo, hi = num_ctx, window - num_gen  # inclusive
    assert hi >= lo, f"window {window} too short for {num_ctx} context + {num_gen} generation frames"
    return int(torch.randint(lo, hi + 1, (1,), device=device, generator=generator).item())
