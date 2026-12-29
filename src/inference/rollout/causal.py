"""Autoregressive chunkwise generation for the full-history causal DiT (``DiTCausal``).

``rollout.ar.ar_generate`` without the memory: from the clean frame-0 condition, each chunk ``[s, s + N)``
with ``s = 1 + k * N`` is denoised conditioned on the sink and all committed history ``[1, s)``, then
committed. Each Euler step is the compact ``generate_chunk`` (sink + history + this chunk), not the
whole-clip forward.

A module of its own so a causal run never imports the memory stack that ``rollout.ar`` pulls in.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.data.frames import infer_fold
from src.diffusion.wan_shift import apply_wan_shift
from src.model.chunkwise_attn.kv_cache import CleanKVCache
from src.utils.ddp import unwrap as _unwrap


def _num_chunks(t_total: int, n: int) -> int:
    """Number of generation chunks for ``T`` frames (frames ``[1, T)`` grouped by ``N``)."""
    return (t_total - 1 + n - 1) // n


@torch.no_grad()
def causal_generate_ar(
    model,
    latents: Tensor,
    c2w: Tensor,
    K: Tensor,
    num_denoise_steps: int = 35,
    wan_shift: float = 1.0,
    seed: int = 0,
    teacher_force: bool = False,
    ctx_residual_t: float = 0.0,
    use_kv_cache: bool = False,
) -> Tensor:
    """Generate frames ``[1, T)`` from the frame-0 condition, chunk by chunk.

    Args:
        model: A :class:`~src.model.dit.dit_causal.DiTCausal` (wrapped or unwrapped).
        latents: ``(B, T, C, H, W)`` clean GT latents; ``latents[:, 0]`` is the I2V condition, and under
            ``teacher_force`` the whole clip is the history.
        c2w: ``(B, PT, 4, 4)`` frame-0-rebased cameras at the pixel rate (folded here).
        K: ``(B, PT, 3, 3)`` intrinsics at the pixel rate.
        num_denoise_steps: Euler steps per chunk.
        wan_shift: Wan shift of the Euler grid; must match training.
        seed: Seed of the per-chunk initial noise.
        teacher_force: Condition on the GT past (the training-time conditioning) instead of the model's
            own generations; ``psnr_tf - psnr_ar`` is then the exposure-bias gap.
        ctx_residual_t: Level stamped on self-generated context frames (their content is not re-noised),
            telling the model how far to trust them; the inference half of ``ctx_noise``. 0.0 claims a
            perfect history. Ignored under ``teacher_force``.
        use_kv_cache: Cache each clean frame's keys/values when it is committed (O(T) instead of
            O(T^2)); equal to the uncached path up to rounding.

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
    N = m.chunk_n
    n_chunks = _num_chunks(T, N)

    # generate_chunk runs on the latent grid: fold the cameras to each latent frame's causal owner.
    f = infer_fold(c2w.shape[1], T)
    c2w_lat, K_lat = c2w[:, ::f][:, :T], K[:, ::f][:, :T]

    gen = torch.zeros_like(latents)
    gen[:, 0] = latents[:, 0]  # clean I2V condition (the permanent sink)

    gnr = torch.Generator(device=device).manual_seed(int(seed))
    ts = apply_wan_shift(torch.linspace(1.0, 0.0, num_denoise_steps + 1, device=device), wan_shift)

    cache = CleanKVCache() if use_kv_cache else None
    # One stamp for the whole rollout: cached keys bake in the AdaLN modulation, so the chunk-0
    # (sink-only) extension must already carry the stamp later chunks use.
    cache_stamp = float(ctx_residual_t) if (not teacher_force and ctx_residual_t > 0.0) else None

    for k in range(n_chunks):
        s = 1 + k * N
        f_hi = min(s + N, T)
        n_read = f_hi - s

        mem = latents if teacher_force else gen

        # Residual stamps on self-generated context; None keeps the trained t = 0 path.
        t_ctx = None
        ctx_n = max(0, min(s, T - N) - 1)  # context frames [1, min(s, T-N)), as generate_chunk reads
        if (not teacher_force) and ctx_residual_t > 0.0 and ctx_n > 0:
            t_ctx = torch.full((B, ctx_n), float(ctx_residual_t), device=device, dtype=torch.float32)

        # The newly clean frames enter the cache once, before the Euler loop.
        if cache is not None:
            with torch.autocast("cuda", dtype=dtype):
                m.extend_clean_cache(cache, mem, min(s, T - N), c2w_lat, K_lat, t_ctx_value=cache_stamp)

        x = torch.randn(B, n_read, *latents.shape[2:], device=device, dtype=torch.float32, generator=gnr)
        for i in range(num_denoise_steps):
            t_cur = float(ts[i])
            dt = t_cur - float(ts[i + 1])
            t_chunk = torch.full((B,), t_cur, device=device, dtype=torch.float32)

            with torch.autocast("cuda", dtype=dtype):
                if cache is not None:
                    v_pred = m.generate_chunk_cached(cache, x.to(dtype), c2w_lat, K_lat, t_chunk, s)
                else:
                    v_pred = m.generate_chunk(mem, x.to(dtype), c2w_lat, K_lat, t_chunk, s, t_ctx=t_ctx)

            x = x - dt * v_pred.float()  # Euler: dx/dt = v, integrate t_cur -> t_next

        gen[:, s:f_hi] = x.to(dtype)

    return gen[:, 1:]


__all__ = ["causal_generate_ar"]
