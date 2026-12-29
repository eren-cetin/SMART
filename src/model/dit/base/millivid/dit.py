"""MilliVid's core diffusion transformer.

Ported from ``src/external/millivid/source/components/dit_per_token_c.py``, itself adapted from
facebookresearch/DiT with one substantive change: adaLN-Zero conditioning is per token rather
than per sample. Every token carries its own modulation vector, which is what lets a single forward
pass mix tokens sitting at different noise levels and different pyramid levels; MilliVid's
coarse-to-fine rollout is built on that property.

Kept close to upstream so it stays diffable against the submodule. Local changes are
marked ``LOCAL EDIT``. Nothing here knows about conditioning streams or token geometry; those live
in :mod:`.adaptive`.

Size presets match upstream exactly, so a port at ``model_size="B"`` reproduces the released
``millivid_192k`` backbone parameter for parameter.
"""

import math
from typing import Literal

import torch
import torch.nn as nn
from einops import rearrange
from timm.models.vision_transformer import Mlp
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

#############
# Attention #
#############


class Attention(nn.Module):
    """Multi-head self-attention with RMS-normalized queries and keys.

    Args:
        dim: Token width; must be divisible by ``num_heads``.
        num_heads: Number of attention heads.
        proj_bias: Whether the output projection carries a bias.
        device: Device for the parameters.
        dtype: Dtype for the parameters.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        proj_bias: bool = True,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ) -> None:
        super().__init__()
        dd = {"device": device, "dtype": dtype}
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, **dd)
        self.q_norm = torch.nn.RMSNorm(self.head_dim, **dd)
        self.k_norm = torch.nn.RMSNorm(self.head_dim, **dd)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, **dd)

    def forward(self, x: Tensor) -> Tensor:
        """Attend over ``(batch, token, channel)`` and project back to the same shape."""
        q, k, v = (
            rearrange(t, "b s (h c) -> b h s c", c=self.head_dim) for t in self.qkv(x).chunk(3, dim=-1)
        )
        # The norms run in fp32 for stability, then return to the value dtype.
        with torch.autocast("cuda", enabled=False):
            # LOCAL EDIT: upstream hardcodes .bfloat16() here, which breaks any fp32 or fp16 run.
            # Following the value dtype is equivalent under the bf16 autocast upstream assumes.
            q = self.q_norm(q.float()).to(v.dtype)
            k = self.k_norm(k.float()).to(v.dtype)

        x = scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b h s c -> b s (h c)")
        return self.proj(x)


##################
# Core DiT Model #
##################


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Apply an adaLN affine. All three arguments are ``(batch, token, channel)``.

    Note the per-token shapes: upstream DiT broadcasts one shift/scale per sample, whereas here
    each token is modulated independently.
    """
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """A DiT block with per-token adaptive layer norm zero (adaLN-Zero) conditioning.

    Args:
        hidden_channels: Token width.
        num_heads: Attention heads.
        mlp_ratio: Feed-forward expansion factor.
    """

    def __init__(self, hidden_channels: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_channels, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_channels, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_channels, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(
            in_features=hidden_channels,
            hidden_features=int(hidden_channels * mlp_ratio),
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_channels, 6 * hidden_channels, bias=True),
        )

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Zero the adaLN modulation so each block starts as the identity.
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Run one block.

        Args:
            x: Tokens, ``(batch, token, channel)``.
            c: Per-token conditioning, ``(batch, token, channel)``.

        Returns:
            The updated tokens, same shape as ``x``.
        """
        c = self.adaLN_modulation(c).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = c
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        return x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


class DiT(nn.Module):
    """A stack of per-token adaLN-Zero DiT blocks, without patchify or read-out.

    Args:
        hidden_channels: Token width.
        depth: Number of blocks.
        num_heads: Attention heads per block.
        mlp_ratio: Feed-forward expansion factor.

    Attributes:
        blocks: The block stack.
        hidden_channels: Token width, read by the modules that wrap this one.
    """

    blocks: nn.ModuleList
    hidden_channels: int

    def __init__(
        self,
        hidden_channels: int = 1152,
        depth: int = 28,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        blocks = [DiTBlock(hidden_channels, num_heads, mlp_ratio) for _ in range(depth)]
        self.blocks = nn.ModuleList(blocks)
        self.hidden_channels = hidden_channels

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Run every block over ``(batch, token, channel)`` tokens and conditioning."""
        for block in self.blocks:
            x = block(x, c)
        return x


##############
# Unpatchify #
##############


class Unpatchify(nn.Module):
    """DiT's final layer: a modulated norm followed by a zero-initialized projection.

    Args:
        hidden_channels: Token width coming in.
        out_channels: Width of the regressed output, i.e. the latent channel count.
    """

    def __init__(self, hidden_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_channels, 2 * hidden_channels, bias=True),
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        """Project ``(batch, token, channel)`` tokens to ``(batch, token, out_channel)``."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


######################
# Timestep Embedding #
######################


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding followed by a two-layer MLP.

    Args:
        hidden_size: Output width.
        embedding_size: Width of the raw sinusoidal features.
    """

    def __init__(self, hidden_size: int, embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.embedding_size = embedding_size

        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)

    def forward(self, t: Tensor) -> Tensor:
        """Embed timesteps of any shape, appending a ``hidden_size`` channel axis.

        Args:
            t: Timesteps in ``[0, 1]``. Any shape; here it is per token, ``(batch, token)``.

        Returns:
            The embedding, ``(*t.shape, hidden_size)``.
        """
        # The sinusoidal basis below is written for the 0-1000 range DiT uses, so rescale.
        t = t * 1000

        half = self.embedding_size // 2
        frequencies = torch.exp(
            -math.log(10000) * torch.linspace(0, 1, half, dtype=torch.float32, device=t.device)
        )
        args = t[..., None] * frequencies
        args = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(args)


######################
# DiT Configurations #
######################


def DiT_XL() -> DiT:
    """The XL preset: 28 blocks of width 1152, 16 heads."""
    return DiT(depth=28, hidden_channels=1152, num_heads=16)


def DiT_L() -> DiT:
    """The L preset: 24 blocks of width 1024, 16 heads."""
    return DiT(depth=24, hidden_channels=1024, num_heads=16)


def DiT_B() -> DiT:
    """The B preset: 12 blocks of width 768, 12 heads. What the released checkpoints use."""
    return DiT(depth=12, hidden_channels=768, num_heads=12)


def DiT_S() -> DiT:
    """The S preset: 12 blocks of width 384, 6 heads."""
    return DiT(depth=12, hidden_channels=384, num_heads=6)


def get_dit(model_size: Literal["S", "B", "L", "XL"]) -> DiT:
    """Build one of the four size presets.

    Args:
        model_size: One of ``"S"``, ``"B"``, ``"L"``, ``"XL"``.

    Returns:
        The constructed block stack.
    """
    return {"S": DiT_S, "B": DiT_B, "L": DiT_L, "XL": DiT_XL}[model_size]()
