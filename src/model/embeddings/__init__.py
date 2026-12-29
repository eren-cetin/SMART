"""Positional-encoding primitives shared by every model: RoPE, camera PRoPE and the GTA warps.

These modules import only torch, einops and diffusers, so importing the package creates no CUDA context.
"""

from .gta import (
    scale_mask,
    se3_value_reps,
    to_token_reps,
    unwarp_output,
    warp_key_or_value,
    warp_query,
)
from .rope import PRoPEConfig, RoPE1D, RoPE2D, apply_prope_rope, build_freqs

__all__ = [
    "PRoPEConfig",
    "RoPE1D",
    "RoPE2D",
    "apply_prope_rope",
    "build_freqs",
    "scale_mask",
    "se3_value_reps",
    "to_token_reps",
    "unwarp_output",
    "warp_key_or_value",
    "warp_query",
]
