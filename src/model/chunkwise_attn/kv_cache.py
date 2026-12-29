"""Clean-prefix KV cache for the chunk-causal rollout.

Rebuilding ``[ SINK | CONTEXT(1..s) | GEN ]`` on every Euler step makes a rollout O(T^2) in clip length;
caching the clean prefix's per-layer keys and values makes it O(T).

The cache is exact. The projections are per-token, and under a self-only or block-causal clean stream
the residual feeding them depends only on clean chunks at or below the token's own, so a clean frame's
key/value is fixed once its chunk is committed. A bidirectional clean stream would break this.

``cached_attn`` / ``cached_block`` mirror ``_ChunkAttentionBase._attend`` and ``ChunkDiTBlockBase._run``
instead of extending them, so the two pairs must be kept in sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from src.model.embeddings.rope import apply_prope_rope

__all__ = ["CleanKVCache", "cached_attn", "cached_block", "clean_row_mask"]


def clean_row_mask(
    group: Tensor,
    frame: Tensor,
    lo: int,
    hi: int,
    N: int,
    W: int,
    sink_self_attend: bool,
    clean_stream: str = "self",
) -> Tensor:
    """Return rows ``[lo, hi)`` of the clean stream of ``chunk_allow_mask`` without building the square.

    The full ``(S, S)`` mask is O(T^2) memory; the cache build needs one row block.
    A second expression of the clean branch of ``mask.py``; the two must agree.

    Args:
        group: ``(S,)`` per-token ``GROUP_*`` code of the clean prefix.
        frame: ``(S,)`` per-token frame index of the same prefix.
        lo: First token index of the row block.
        hi: One past its last token index.
        N: Frames per generation chunk.
        W: Clean context window width, in frames.
        sink_self_attend: The model's ``sink_self_attend`` setting.
        clean_stream: The model's clean-stream rule; see :func:`~.mask.chunk_allow_mask`.

    Returns:
        ``(hi - lo, S)`` bool allow mask on ``group``'s device.
    """
    from .geometry import GROUP_CONTEXT, GROUP_SINK

    S = group.shape[0]
    dev = group.device
    rows = torch.arange(lo, hi, device=dev)[:, None]
    mask = rows == torch.arange(S, device=dev)[None, :]
    if sink_self_attend:
        is_sink_row = (group[lo:hi] == GROUP_SINK)[:, None]
        is_sink_col = (group == GROUP_SINK)[None, :].expand_as(mask)
        mask = torch.where(is_sink_row, is_sink_col, mask)

    if clean_stream == "block_causal":
        c = ((frame - 1) // N).clamp(min=0)
        reach = W // N
        mask = mask | (group == GROUP_SINK)[None, :]
        mask = mask | (
            (group[lo:hi] == GROUP_CONTEXT)[:, None]
            & (group == GROUP_CONTEXT)[None, :]
            & (c[None, :] <= c[lo:hi, None])
            & (c[None, :] >= c[lo:hi, None] - reach)
        )
    elif clean_stream != "self":
        raise ValueError(f"clean_stream must be 'self' | 'block_causal'; got {clean_stream!r}")

    return mask


@dataclass
class CleanKVCache:
    """Per-layer key/value tensors of the committed clean prefix of one rollout.

    Attributes:
        k: One ``(B, num_heads, S_clean, head_dim)`` post-RoPE key tensor per DiT layer.
        v: One ``(B, num_heads, S_clean, head_dim)`` value tensor per DiT layer.
        n_frames: Clean frames cached, the sink being frame 0; always ``[0, n_frames)``.
        ctx_stamp: The context timestep the entries were built under. Keys bake in the AdaLN modulation,
            so they are valid only while that stamp stays fixed (:meth:`assert_stamp`).
        sink_lat: The ``(B, 1, C, H, W)`` frame-0 latent of the sink rows, kept for
            ``MemoryDiT.sink_t_mode`` (eval-only diagnostic).
    """

    k: list[Tensor] = field(default_factory=list)
    v: list[Tensor] = field(default_factory=list)
    n_frames: int = 0
    ctx_stamp: float | None = None
    sink_lat: Tensor | None = None

    @property
    def n_tokens(self) -> int:
        """Cached clean tokens, or 0 while the cache is empty."""
        return 0 if not self.k else int(self.k[0].shape[2])

    def assert_stamp(self, stamp: float | None) -> None:
        """Raise if the context timestep changed since the cache was built."""
        s = 0.0 if stamp is None else float(stamp)
        if self.ctx_stamp is None:
            self.ctx_stamp = s
        elif abs(self.ctx_stamp - s) > 0:
            raise ValueError(
                f"context timestep changed from {self.ctx_stamp} to {s} after the cache was built; "
                "cached keys bake in the AdaLN modulation, so they are stale. Rebuild the cache "
                "per chunk, or keep the stamp frame-independent."
            )

    def append(self, layer: int, k: Tensor, v: Tensor) -> None:
        """Append one layer's newly computed clean ``(k, v)`` along the sequence axis."""
        if layer < len(self.k):
            self.k[layer] = torch.cat([self.k[layer], k], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v], dim=2)
        else:
            assert layer == len(self.k), f"layers must be appended in order; got {layer} after {len(self.k)}"
            self.k.append(k)
            self.v.append(v)

    def memory_bytes(self) -> int:
        """Total bytes held by the cached key/value tensors."""
        return sum(t.numel() * t.element_size() for t in (*self.k, *self.v))


def cached_attn(
    attn,
    x: Tensor,
    cam_per_token: tuple[Tensor, Tensor],
    freqs: tuple[Tensor, Tensor],
    t_idx_per_token: Tensor,
    h_pos: Tensor,
    w_pos: Tensor,
    k_prev: Tensor | None = None,
    v_prev: Tensor | None = None,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Attend ``x`` against ``[cached | x]`` with the q/k/v math of ``ChunkAttention``.

    Runs through plain SDPA: ``_flex_attention_padded`` assumes ``S_q == S_kv``.

    Args:
        attn: The layer's :class:`ChunkAttention`, used for its projections and norms.
        x: ``(B, S_q, dim)`` modulated input of the tokens being computed.
        cam_per_token: ``(P, P_inv)`` of those tokens, each ``(B, S_q, 4, 4)`` fp32.
        freqs: The model-level ``(freqs_cos, freqs_sin)`` tables.
        t_idx_per_token: ``(B, S_q)`` absolute temporal-RoPE index.
        h_pos: ``(S_q,)`` in-frame grid row.
        w_pos: ``(S_q,)`` in-frame grid col.
        k_prev: ``(B, H, S_cache, D)`` cached post-RoPE keys, or ``None``.
        v_prev: ``(B, H, S_cache, D)`` cached values, or ``None``.
        mask: ``(S_q, S_cache + S_q)`` bool allow mask, or ``None`` for dense attention (the generation
            rows are all-True; the cache build passes the clean rows).

    Returns:
        ``(out, k, v)``: the ``(B, S_q, dim)`` output and this call's own ``(B, H, S_q, D)`` key/value.
    """
    q = rearrange(attn.q_norm(attn.q_proj(x)), "b s (h d) -> b s h d", h=attn.num_heads)
    k = rearrange(attn.k_norm(attn.k_proj(x)), "b s (h d) -> b s h d", h=attn.num_heads)
    v = rearrange(attn.v_proj(x), "b s (h d) -> b s h d", h=attn.num_heads)

    P_per_token, P_inv_per_token = cam_per_token
    q = apply_prope_rope(
        q, P_per_token.transpose(-1, -2), t_idx_per_token, freqs, attn.prope_cfg, h_pos, w_pos
    )
    k = apply_prope_rope(k, P_inv_per_token, t_idx_per_token, freqs, attn.prope_cfg, h_pos, w_pos)

    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    k_full = k if k_prev is None else torch.cat([k_prev, k], dim=2)
    v_full = v if v_prev is None else torch.cat([v_prev, v], dim=2)

    out = F.scaled_dot_product_attention(
        q, k_full, v_full, attn_mask=None if mask is None else mask[None, None]
    )
    out = rearrange(out, "b h s d -> b s (h d)")
    return attn.o_proj(out), k, v


def cached_block(
    blk,
    x: Tensor,
    e_mod: Tensor,
    cam_per_token: tuple[Tensor, Tensor],
    freqs: tuple[Tensor, Tensor],
    t_idx_per_token: Tensor,
    h_pos: Tensor,
    w_pos: Tensor,
    k_prev: Tensor | None = None,
    v_prev: Tensor | None = None,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run one DiT block over ``x`` against a cached prefix.

    The body of ``ChunkDiTBlockBase._run`` with :func:`cached_attn` in place of ``blk.attn``.

    Args:
        blk: The :class:`ChunkDiTBlockWithPRoPE` layer to run.
        x: ``(B, S_q, dim)`` residual stream of the tokens being computed.
        e_mod: ``(B, S_q, 6, dim)`` fp32 per-token timestep modulation.
        cam_per_token: ``(P, P_inv)`` of those tokens.
        freqs: The model-level RoPE tables.
        t_idx_per_token: ``(B, S_q)`` absolute temporal index.
        h_pos: ``(S_q,)`` in-frame grid row.
        w_pos: ``(S_q,)`` in-frame grid col.
        k_prev: This layer's cached keys, or ``None``.
        v_prev: This layer's cached values, or ``None``.
        mask: ``(S_q, S_cache + S_q)`` bool allow mask, or ``None`` for dense.

    Returns:
        ``(x, k, v)``: the updated residual stream and this call's key/value.
    """
    e = blk._modulation_chunks(e_mod)
    dtype = x.dtype

    with torch.autocast(device_type=x.device.type, enabled=False):
        x_attn_in = (blk.norm1(x).float() * (1 + e[1]) + e[0]).to(dtype)

    y, k, v = cached_attn(
        blk.attn,
        x_attn_in,
        cam_per_token=cam_per_token,
        freqs=freqs,
        t_idx_per_token=t_idx_per_token,
        h_pos=h_pos,
        w_pos=w_pos,
        k_prev=k_prev,
        v_prev=v_prev,
        mask=mask,
    )
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = (x.float() + y.float() * e[2]).to(dtype)

    with torch.autocast(device_type=x.device.type, enabled=False):
        ffn_in = (blk.norm2(x).float() * (1 + e[4]) + e[3]).to(dtype)
    y = blk.ffn(ffn_in)
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = (x.float() + y.float() * e[5]).to(dtype)

    return x, k, v
