"""The Wan-style DiT block both chunkwise blocks share; they differ only in their attention layer.

Pipeline (as ``WanAttentionBlock.forward``), with the modulation applied per token:

    e = (self.modulation + e_mod).chunk(6, dim=2)       # six (B, S, dim), fp32
    x = x + e[2] * attn(norm1(x) * (1 + e[1]) + e[0], ...)
    x = x + e[5] * ffn (norm2(x) * (1 + e[4]) + e[3])

The affine math runs in fp32; ``attn`` / ``ffn`` run in ``x.dtype``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from wan.modules.model import WanLayerNorm


class ChunkDiTBlockBase(nn.Module):
    """``norm1 -> modulated attention -> norm2 -> modulated FFN`` around a given attention module.

    ``cross_attn`` and ``norm3`` are ``nn.Identity`` (no params, no state_dict entries): the block conditions
    only through the per-token timestep modulation.

    Args:
        dim: Model hidden size.
        ffn_dim: Inner width of the Wan FFN.
        attn: The self-attention module, registered as ``attn``.
        norm_eps: Epsilon for the affine-free ``WanLayerNorm`` layers.

    Attributes:
        modulation: ``(1, 6, dim)`` per-block modulation parameter added to ``e_mod``.
    """

    def __init__(self, dim: int, ffn_dim: int, attn: nn.Module, norm_eps: float = 1e-6):
        super().__init__()
        # Affine-free norms: the modulation owns the scale and shift, as in WanAttentionBlock.
        self.norm1 = WanLayerNorm(dim, eps=norm_eps, elementwise_affine=False)
        self.attn = attn
        self.norm3 = nn.Identity()
        self.cross_attn = nn.Identity()
        self.norm2 = WanLayerNorm(dim, eps=norm_eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def _modulation_chunks(self, e_mod: Tensor) -> tuple[Tensor, ...]:
        """Split ``self.modulation + e_mod`` ``(B, S, 6, dim)`` into the six ``(B, S, dim)`` fp32 modulators.

        Order: ``(shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn)``.
        """
        assert e_mod.dtype == torch.float32, f"e_mod must be fp32; got {e_mod.dtype}"
        assert e_mod.dim() == 4 and e_mod.shape[2] == 6, (
            f"e_mod must be (B, S, 6, dim); got shape {tuple(e_mod.shape)}"
        )
        chunks = (self.modulation.unsqueeze(1) + e_mod).chunk(6, dim=2)
        return tuple(c.squeeze(2) for c in chunks)

    def _run(self, x: Tensor, e_mod: Tensor, **attn_kwargs) -> Tensor:
        """Run the block over ``x`` ``(B, S, dim)``; ``attn_kwargs`` go to ``self.attn``."""
        e = self._modulation_chunks(e_mod)
        dtype = x.dtype

        with torch.autocast(device_type=x.device.type, enabled=False):
            x_attn_in = (self.norm1(x).float() * (1 + e[1]) + e[0]).to(dtype)

        y = self.attn(x_attn_in, **attn_kwargs)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = (x.float() + y.float() * e[2]).to(dtype)

        with torch.autocast(device_type=x.device.type, enabled=False):
            ffn_in = (self.norm2(x).float() * (1 + e[4]) + e[3]).to(dtype)

        y = self.ffn(ffn_in)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = (x.float() + y.float() * e[5]).to(dtype)

        return x
