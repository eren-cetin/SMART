"""Chunkwise DiT primitives: token geometry, the chunk-causal mask, the attentions, the DiT blocks and
the clean-prefix KV cache.

Only ``geometry`` is re-exported here (pure torch, importable without CUDA); the modules that pull in
``flex_attention`` are imported by their consumers.
"""

from __future__ import annotations

from .geometry import (
    GROUP_COARSE,
    GROUP_CONTEXT,
    GROUP_GEN,
    GROUP_SINK,
    TokenIndex,
    build_token_cams,
    build_token_index,
)

__all__ = [
    "GROUP_SINK",
    "GROUP_CONTEXT",
    "GROUP_COARSE",
    "GROUP_GEN",
    "TokenIndex",
    "build_token_index",
    "build_token_cams",
]
