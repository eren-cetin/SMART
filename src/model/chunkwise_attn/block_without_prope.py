"""Wan-style DiT block with the PRoPE-free chunkwise attention (see ``block_base`` for the pipeline)."""

from __future__ import annotations

from torch import Tensor

from .attention import ChunkAttentionWithoutPRoPE
from .block_base import ChunkDiTBlockBase


class ChunkDiTBlockWithoutPRoPE(ChunkDiTBlockBase):
    """PRoPE-free Wan-style DiT block: q/k carry temporal + 2D spatial RoPE, no camera.

    Args:
        dim: Model hidden size.
        num_heads: Number of attention heads (``head_dim = dim // num_heads``).
        ffn_dim: Inner width of the Wan FFN.
        patches_per_frame: Tokens per frame.
        norm_eps: Epsilon for the ``WanLayerNorm`` layers and the attention's q/k RMSNorm.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        patches_per_frame: int = 16,
        norm_eps: float = 1e-6,
    ):
        attn = ChunkAttentionWithoutPRoPE(
            dim,
            num_heads,
            patches_per_frame=patches_per_frame,
            norm_eps=norm_eps,
        )
        super().__init__(dim, ffn_dim, attn, norm_eps)

    def forward(
        self,
        x: Tensor,
        e_mod: Tensor,
        freqs: tuple[Tensor, Tensor],
        t_idx_per_token: Tensor,
        h_pos: Tensor,
        w_pos: Tensor,
        block_mask,
    ) -> Tensor:
        """Run one block; arguments as :meth:`ChunkDiTBlockWithPRoPE.forward` without the cameras."""
        return self._run(
            x,
            e_mod,
            freqs=freqs,
            t_idx_per_token=t_idx_per_token,
            h_pos=h_pos,
            w_pos=w_pos,
            block_mask=block_mask,
        )


__all__ = ["ChunkDiTBlockWithoutPRoPE"]
