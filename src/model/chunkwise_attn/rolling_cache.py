"""Windowed clean-KV-cache rollout for a ``DiTCausal`` trained with a context window.

A clean key is computed once, when its frame is committed, under the model's own ``W``; a generation
chunk reads the sink plus the last ``W`` frames of that cache. This matches the windowed training
forward, where the block-causal clean stream compounds across layers to the whole prefix (the compact
``DiTCausal.generate_chunk`` rebuild does not). Free-function counterparts of
``DiTCausal.extend_clean_cache`` / ``generate_chunk_cached``.

Note:
    Compute per step is O(W), but keys are sliced, not evicted, so memory stays O(T).
"""

from __future__ import annotations

import torch
from torch import Tensor

from .geometry import _assemble_token_index, build_token_cams
from .kv_cache import CleanKVCache, cached_block, clean_row_mask


@torch.no_grad()
def extend_clean_cache_windowed(
    model,
    cache: CleanKVCache,
    mem: Tensor,
    upto: int,
    c2w: Tensor,
    K: Tensor,
    W: int,
    clean_stream: str = "block_causal",
    t_ctx_value: float | None = None,
) -> None:
    """Append clean frames ``[cache.n_frames, upto)``, built at the model's window ``W``.

    ``DiTCausal.extend_clean_cache`` with the real window passed to ``clean_row_mask`` instead of
    ``W = T``, so a committed key carries the ``W // N`` reach it had in training.

    Args:
        model: The unwrapped :class:`~src.model.dit.dit_causal.DiTCausal`.
        cache: Cache to extend in place.
        mem: ``(B, >= upto, C, H, W)`` committed history.
        upto: Exclusive end frame; no-op when ``upto <= cache.n_frames``.
        c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
        K: ``(B, T, 3, 3)`` intrinsics, latent rate.
        W: Clean context window, in frames.
        clean_stream: The model's clean-stream rule.
        t_ctx_value: Context timestep stamp, or ``None`` for clean ``t = 0``.
    """
    cache.assert_stamp(t_ctx_value)
    lo, hi = cache.n_frames, int(upto)
    if hi <= lo:
        return

    B, device, N, ppf = mem.shape[0], mem.device, model.chunk_n, model.ppf
    assert lo == 0 or (lo - 1) % N == 0, f"cache must extend on a clean-chunk boundary; got lo={lo}"

    idx = _assemble_token_index(
        [0], list(range(1, hi)), [], N, ppf, model.grid_w, device, use_coarse=False
    )
    allow = clean_row_mask(
        idx.group, idx.frame, lo * ppf, hi * ppf, N, W, model.sink_self_attend, clean_stream
    )
    new = slice(lo * ppf, hi * ppf)

    lat = mem[:, lo:hi]
    x = model._patch_embed(model._with_cond(lat, lat, 1.0))
    P, P_inv = build_token_cams(c2w.float(), K.float(), idx, ppf, model.trans_scale)
    cam = (P[:, new].to(x.dtype), P_inv[:, new].to(x.dtype))

    # The SINK stays at t = 0; CONTEXT frames carry the stamp when one is given.
    t_tok = torch.zeros(B, x.shape[1], device=device, dtype=torch.float32)
    if t_ctx_value is not None:
        t_tok[:, :] = float(t_ctx_value)
        if lo == 0:
            t_tok[:, :ppf] = 0.0

    _, e_mod = model.embed_timesteps(t_tok)
    t_idx = idx.t_idx[new][None].expand(B, -1)

    for i, block in enumerate(model.blocks):
        x, k, v = cached_block(
            block, x, e_mod, cam, model.freqs, t_idx, idx.h_pos[new], idx.w_pos[new],
            k_prev=cache.k[i] if i < len(cache.k) else None,
            v_prev=cache.v[i] if i < len(cache.v) else None,
            mask=allow,
        )
        cache.append(i, k, v)

    cache.n_frames = hi


@torch.no_grad()
def generate_chunk_rolling(
    model,
    cache: CleanKVCache,
    noisy_chunk: Tensor,
    c2w: Tensor,
    K: Tensor,
    t_chunk: Tensor,
    s: int,
    W: int,
) -> Tensor:
    """Predict the velocity of chunk ``s`` from the sink plus the last ``W`` cached clean frames.

    The cache is sliced, not masked, so attention stays dense and the per-step cost is O(W).

    Args:
        model: The unwrapped :class:`~src.model.dit.dit_causal.DiTCausal`.
        cache: Clean cache, extended to at least ``min(s, T - N)`` frames by
            :func:`extend_clean_cache_windowed` under the same ``W``.
        noisy_chunk: ``(B, n_read, C, H, W)`` current noised generation frames.
        c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
        K: ``(B, T, 3, 3)`` intrinsics, latent rate.
        t_chunk: ``(B,)`` diffusion timestep of this chunk's GEN tokens.
        s: Chunk start frame (``1 + t * N``).
        W: Clean context window, in frames.

    Returns:
        ``(B, n_read, C, H, W)`` velocity prediction for frames ``[s, s + n_read)``.
    """
    B, device = noisy_chunk.shape[0], noisy_chunk.device
    T, N, ppf = c2w.shape[1], model.chunk_n, model.ppf
    n_read = noisy_chunk.shape[1]
    ctx_lo, ctx_hi = max(1, s - W), min(s, T - N)
    assert cache.n_frames >= ctx_hi, (
        f"cache holds {cache.n_frames} clean frames but chunk s={s} reads up to {ctx_hi}; "
        "call extend_clean_cache_windowed before generating this chunk"
    )

    idx = _assemble_token_index(
        [], [], list(range(s, s + n_read)), N, ppf, model.grid_w, device, use_coarse=False
    )
    x = model._patch_embed(model._with_cond(noisy_chunk, None, 0.0))
    P, P_inv = build_token_cams(c2w.float(), K.float(), idx, ppf, model.trans_scale)
    cam = (P.to(x.dtype), P_inv.to(x.dtype))

    t_tok = t_chunk[:, None].expand(B, x.shape[1]).to(torch.float32)
    e_time, e_mod = model.embed_timesteps(t_tok)
    t_idx = idx.t_idx[None].expand(B, -1)

    # The sink plus the window's frames; frame f owns tokens [f*ppf, (f+1)*ppf).
    keep = torch.cat(
        [
            torch.arange(ppf, device=device),
            torch.arange(ctx_lo * ppf, max(ctx_lo, ctx_hi) * ppf, device=device),
        ]
    )

    for i, block in enumerate(model.blocks):
        x, _, _ = cached_block(
            block, x, e_mod, cam, model.freqs, t_idx, idx.h_pos, idx.w_pos,
            k_prev=cache.k[i][:, :, keep], v_prev=cache.v[i][:, :, keep], mask=None,
        )

    return model._unpatchify(model._head_forward(x, e_time), n_q=n_read)


__all__ = ["extend_clean_cache_windowed", "generate_chunk_rolling"]
