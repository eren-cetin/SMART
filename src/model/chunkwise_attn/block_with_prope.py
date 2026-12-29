"""Wan-style DiT block with the chunkwise PRoPE attention (see ``block_base`` for the pipeline)."""

from __future__ import annotations

from torch import Tensor

from .attention import ChunkAttention
from .block_base import ChunkDiTBlockBase


class ChunkDiTBlockWithPRoPE(ChunkDiTBlockBase):
    """Wan-style DiT block: ``norm1 -> modulated ChunkAttention -> norm2 -> modulated FFN``.

    Args:
        dim: Model hidden size.
        num_heads: Number of attention heads (``head_dim = dim // num_heads``).
        ffn_dim: Inner width of the Wan FFN.
        patches_per_frame: Tokens per frame.
        norm_eps: Epsilon for the ``WanLayerNorm`` layers and the attention's q/k RMSNorm.
        rerope_last_k_temporal: ``d_cam`` PRoPE width forwarded to ``ChunkAttention``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        patches_per_frame: int = 16,
        norm_eps: float = 1e-6,
        rerope_last_k_temporal: int = 20,
    ):
        attn = ChunkAttention(
            dim,
            num_heads,
            patches_per_frame=patches_per_frame,
            norm_eps=norm_eps,
            rerope_last_k_temporal=rerope_last_k_temporal,
        )
        super().__init__(dim, ffn_dim, attn, norm_eps)

    def forward(
        self,
        x: Tensor,
        e_mod: Tensor,
        cam_per_token: tuple[Tensor, Tensor],
        freqs: tuple[Tensor, Tensor],
        t_idx_per_token: Tensor,
        h_pos: Tensor,
        w_pos: Tensor,
        block_mask,
    ) -> Tensor:
        """Run one block over the concatenated token sequence.

        Args:
            x: ``(B, S, dim)`` residual stream.
            e_mod: ``(B, S, 6, dim)`` fp32 per-token timestep modulation (clean tokens carry ``t = 0``,
                each generation chunk its own diffusion timestep).
            cam_per_token: ``(P, P_inv)`` PRoPE cam tuple, each ``(B, S, 4, 4)`` fp32.
            freqs: ``(freqs_cos_all, freqs_sin_all)`` model-level RoPE buffers.
            t_idx_per_token: ``(B, S)`` long temporal-RoPE index.
            h_pos: ``(S,)`` long in-frame grid row.
            w_pos: ``(S,)`` long in-frame grid col.
            block_mask: The flex_attention ``BlockMask`` (or an SDPA bool mask) for ``self.attn``.

        Returns:
            ``(B, S, dim)`` updated residual stream.
        """
        return self._run(
            x,
            e_mod,
            cam_per_token=cam_per_token,
            freqs=freqs,
            t_idx_per_token=t_idx_per_token,
            h_pos=h_pos,
            w_pos=w_pos,
            block_mask=block_mask,
        )


__all__ = ["ChunkDiTBlockWithPRoPE"]
