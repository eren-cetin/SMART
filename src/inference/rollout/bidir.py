"""Whole-clip flow-matching sampler for the bidirectional pretraining DiT (``DiTBidir``).

The model has no causality: every generation frame attends to every other one at one noise level, so the
whole clip is denoised jointly by a plain Euler integration, one forward per step.

A module of its own so a pretraining run never imports the memory stack that ``rollout.ar`` pulls in.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.diffusion.wan_shift import apply_wan_shift
from src.utils.ddp import unwrap as _unwrap


@torch.no_grad()
def bidir_generate(
    model,
    latents: Tensor,
    c2w: Tensor,
    K: Tensor,
    num_denoise_steps: int = 35,
    wan_shift: float = 1.0,
    seed: int = 0,
) -> Tensor:
    """Generate frames ``[1, T)`` jointly from the frame-0 condition.

    Args:
        model: A :class:`~src.model.dit.dit_bidir.DiTBidir` (wrapped or unwrapped).
        latents: ``(B, T, C, H, W)`` clean GT latents; only frame 0 (the sink) is read.
        c2w: ``(B, PT, 4, 4)`` frame-0-rebased cameras at the pixel rate (the model folds them).
        K: ``(B, PT, 3, 3)`` intrinsics at the pixel rate.
        num_denoise_steps: Euler steps over the whole clip.
        wan_shift: Wan shift of the Euler grid; must match training.
        seed: Seed of the initial noise.

    Returns:
        The ``(B, T - 1, C, H, W)`` generated latents for frames ``[1, T)``.
    """
    m = _unwrap(model)
    m.eval()
    device = latents.device
    dtype = m.patch_embedding.weight.dtype
    if dtype == torch.float32:  # fp32 master params train under bf16 autocast; roll out the same way
        dtype = torch.bfloat16
    B, T = latents.shape[:2]

    gnr = torch.Generator(device=device).manual_seed(int(seed))
    ts = apply_wan_shift(torch.linspace(1.0, 0.0, num_denoise_steps + 1, device=device), wan_shift)
    x = torch.randn(B, T - 1, *latents.shape[2:], device=device, dtype=torch.float32, generator=gnr)

    for i in range(num_denoise_steps):
        t_cur = float(ts[i])
        dt = t_cur - float(ts[i + 1])
        t_gen = torch.full((B, 1), t_cur, device=device, dtype=torch.float32)

        with torch.autocast("cuda", dtype=dtype):
            v_pred = m(latents, c2w, K, x.to(dtype), t_gen)

        x = x - dt * v_pred.float()  # Euler: dx/dt = v, integrate t_cur -> t_next

    return x.to(dtype)


__all__ = ["bidir_generate"]
