"""Chunk-causal self-attention for the chunkwise DiTs, with or without camera PRoPE.

Self-attention over the token sequence ``[ SINK | CONTEXT | GENERATION ]``. Head channels are split
``[d_t | d_cam | d_h | d_w]``::

    d_h = d_w = 2 * (head_dim // 6)
    dc    = head_dim - 4 * (head_dim // 6)        (== d_t + d_cam)
    d_cam = rerope_last_k_temporal                (must be %4==0 and <= dc)
    d_t   = dc - d_cam

``d_t`` carries the temporal RoPE, ``d_cam`` the 4x4 block-diagonal camera PRoPE (``P^T`` on q, ``P^-1``
on k) and ``d_h + d_w`` the 2D RoPE of the in-frame patch grid.
"""

from __future__ import annotations

import math

import torch
import torch._dynamo  # noqa: F401 -- config touched below
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from wan.modules.model import WanRMSNorm

from src.model.embeddings.rope import PRoPEConfig, apply_prope_rope

# Eager flex_attention materializes the full (S, S) scores and OOMs at the DiT sequence length; the
# compiled path is a block-sparse Triton kernel. Dynamo compiles one kernel per padded sequence length,
# and the compact per-chunk rollout (generate_chunk) walks through ~10 of them as its window fills, past
# torch's default recompile limit of 8, after which it silently falls back to eager. The shape count is
# bounded by the window, so a higher ceiling is safe.
for _lim in ("recompile_limit", "cache_size_limit"):  # renamed across torch versions; set what exists
    if hasattr(torch._dynamo.config, _lim):
        setattr(torch._dynamo.config, _lim, 32)
        break

_flex_attention_compiled = torch.compile(flex_attention, dynamic=False)


def _flex_kernel_options() -> dict | None:
    """Cap the FlexAttention block sizes on low-shared-memory GPUs (else None = autotune default).

    At head_dim=128 the autotuner's 128x128 blocks need ~112KB shared memory; consumer GPUs
    (RTX 4090/3090, ~99KB) then hit "No valid triton configs" at compile. Capping to 64x64 fits
    their shared memory. GPUs with >=128KB keep the autotuned default.
    """
    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    smem = getattr(p, "shared_memory_per_block_optin", 0) or p.shared_memory_per_block
    return {"BLOCK_M": 64, "BLOCK_N": 64} if smem < 128 * 1024 else None


def _flex_attention_padded(q: Tensor, k: Tensor, v: Tensor, block_mask: BlockMask) -> Tensor:
    """Pad ``(q, k, v)`` ``(B, H, S, D)`` to a multiple of 128 along ``S``, attend, then unpad.

    ``block_mask`` must be built for the padded length, with the padding disallowed.
    """
    S = q.shape[2]
    S_padded = math.ceil(S / 128) * 128
    pad = S_padded - S

    if pad > 0:
        zeros = lambda t: t.new_zeros(t.shape[0], t.shape[1], pad, t.shape[3])  # noqa: E731
        q = torch.cat([q, zeros(q)], dim=2)
        k = torch.cat([k, zeros(k)], dim=2)
        v = torch.cat([v, zeros(v)], dim=2)

    out: Tensor = _flex_attention_compiled(
        q, k, v, block_mask=block_mask, kernel_options=_flex_kernel_options()
    )
    if pad > 0:
        out = out[:, :, :S]

    return out


class _ChunkAttentionBase(nn.Module):
    """Projections, q/k norms and the attention dispatch both chunk attentions share.

    The per-token grid positions and temporal index are supplied by the caller (``geometry.TokenIndex``):
    they vary per stream in the concatenated sequence.

    Args:
        dim: Model hidden size.
        num_heads: Number of attention heads.
        patches_per_frame: Tokens per frame (must be a perfect square).
        norm_eps: Epsilon for the q/k RMSNorm.
        prope_cfg: The layer's RoPE / PRoPE channel split.
    """

    def __init__(
        self, dim: int, num_heads: int, patches_per_frame: int, norm_eps: float, prope_cfg: PRoPEConfig
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # bias=True and WanRMSNorm over the full dim before the head split, as WanSelfAttention.
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.q_norm = WanRMSNorm(dim, eps=norm_eps)
        self.k_norm = WanRMSNorm(dim, eps=norm_eps)

        self.prope_cfg = prope_cfg

        self.patches_per_frame = patches_per_frame
        grid_side = int(round(patches_per_frame**0.5))
        assert grid_side * grid_side == patches_per_frame, "patches_per_frame must be a perfect square"
        self.grid_h = self.grid_w = grid_side

    def _attend(
        self,
        x: Tensor,
        cam_matrix_q: Tensor | None,
        cam_matrix_k: Tensor | None,
        freqs: tuple[Tensor, Tensor],
        t_idx_per_token: Tensor,
        h_pos: Tensor,
        w_pos: Tensor,
        block_mask: BlockMask | Tensor,
    ) -> Tensor:
        """Project q/k/v, rotate q/k with (PRoPE +) RoPE and attend under ``block_mask``.

        A flex_attention ``BlockMask`` runs the compiled padded-flex kernel; a plain ``(S, S)`` bool allow
        mask falls back to SDPA (the CPU / no-flex path).
        """
        q = rearrange(self.q_norm(self.q_proj(x)), "b s (h d) -> b s h d", h=self.num_heads)
        k = rearrange(self.k_norm(self.k_proj(x)), "b s (h d) -> b s h d", h=self.num_heads)
        v = rearrange(self.v_proj(x), "b s (h d) -> b s h d", h=self.num_heads)

        q = apply_prope_rope(q, cam_matrix_q, t_idx_per_token, freqs, self.prope_cfg, h_pos, w_pos)
        k = apply_prope_rope(k, cam_matrix_k, t_idx_per_token, freqs, self.prope_cfg, h_pos, w_pos)

        # (B, H, S, D) for the attention kernel.
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if isinstance(block_mask, BlockMask):
            out = _flex_attention_padded(q, k, v, block_mask=block_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=block_mask[None, None])

        out = rearrange(out, "b h s d -> b s (h d)")
        return self.o_proj(out)


class ChunkAttention(_ChunkAttentionBase):
    """Causal-windowed self-attention with 3D PRoPE on q/k.

    Channel order ``[d_t | d_cam | d_h | d_w]``: ``d_h = d_w = 2 * (head_dim // 6)``,
    ``dc = head_dim - 4 * (head_dim // 6)``, ``d_cam = rerope_last_k_temporal``, ``d_t = dc - d_cam``.

    Args:
        dim: Model hidden size.
        num_heads: Number of attention heads.
        patches_per_frame: Tokens per frame (must be a perfect square).
        norm_eps: Epsilon for the q/k RMSNorm.
        rerope_last_k_temporal: ``d_cam`` width; divisible by 4 and ``<= dc``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        patches_per_frame: int = 16,
        norm_eps: float = 1e-6,
        rerope_last_k_temporal: int = 20,
    ):
        prope_cfg = PRoPEConfig.swa_default(dim // num_heads, rerope_last_k_temporal)
        super().__init__(dim, num_heads, patches_per_frame, norm_eps, prope_cfg)

    def forward(
        self,
        x: Tensor,
        cam_per_token: tuple[Tensor, Tensor],
        freqs: tuple[Tensor, Tensor],
        t_idx_per_token: Tensor,
        h_pos: Tensor,
        w_pos: Tensor,
        block_mask: BlockMask | Tensor,
    ) -> Tensor:
        """Run one PRoPE chunk-causal attention pass.

        Args:
            x: ``(B, S, dim)`` input.
            cam_per_token: ``(P, P_inv)``, each ``(B, S, 4, 4)`` fp32, from ``geometry.build_token_cams``;
                ``P^T`` rotates q and ``P_inv`` rotates k.
            freqs: ``(freqs_cos_all, freqs_sin_all)`` model-level buffers from ``build_freqs``.
            t_idx_per_token: ``(B, S)`` long temporal-RoPE index.
            h_pos: ``(S,)`` long in-frame grid row.
            w_pos: ``(S,)`` long in-frame grid col.
            block_mask: A flex_attention ``BlockMask``, or an ``(S, S)`` bool allow mask (``allow[q, k]``).

        Returns:
            ``(B, S, dim)`` attention output.
        """
        P_per_token, P_inv_per_token = cam_per_token
        return self._attend(
            x,
            P_per_token.transpose(-1, -2),
            P_inv_per_token,
            freqs,
            t_idx_per_token,
            h_pos,
            w_pos,
            block_mask,
        )


class ChunkAttentionWithoutPRoPE(_ChunkAttentionBase):
    """Causal-windowed self-attention with temporal + 2D spatial RoPE, no camera PRoPE.

    The channel split is :meth:`PRoPEConfig.no_prope` (``d_cam = 0``, the freed budget on the temporal
    RoPE), so the layer is invariant to the scene's poses and intrinsics.

    Args:
        dim: Model hidden size.
        num_heads: Number of attention heads.
        patches_per_frame: Tokens per frame (must be a perfect square).
        norm_eps: Epsilon for the q/k RMSNorm.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        patches_per_frame: int = 16,
        norm_eps: float = 1e-6,
    ):
        super().__init__(dim, num_heads, patches_per_frame, norm_eps, PRoPEConfig.no_prope(dim // num_heads))

    def forward(
        self,
        x: Tensor,
        freqs: tuple[Tensor, Tensor],
        t_idx_per_token: Tensor,
        h_pos: Tensor,
        w_pos: Tensor,
        block_mask: BlockMask | Tensor,
    ) -> Tensor:
        """Run one PRoPE-free chunk-causal attention pass; arguments as :meth:`ChunkAttention.forward`."""
        return self._attend(x, None, None, freqs, t_idx_per_token, h_pos, w_pos, block_mask)


__all__ = ["ChunkAttention", "ChunkAttentionWithoutPRoPE", "_flex_attention_padded"]
