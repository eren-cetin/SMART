"""Windowed chunk-causal attention mask of the chunkwise DiT layout.

``chunk_allow_mask`` is a pure predicate over the token index tensors (CPU-testable);
``build_chunk_blockmask`` compiles it into a flex_attention ``BlockMask`` padded to a multiple of 128.

Allow rules for a GENERATION query in chunk ``t`` (chunk start ``s = 1 + t*N``):

    sink    : always
    context : ``s - W <= f_k < s``   (clean past window; never the context copy of its own frames)
    coarse  : ``t_k == t``           (only when the optional COARSE stream is present)
    gen     : ``t_k == t``           (bidirectional within the chunk)

Clean (non-GENERATION) rows attend to themselves only, the SINK block opening up under
``sink_self_attend``. ``clean_stream="block_causal"`` gives ACDiT's SCAM clean stream instead: a clean
token reads its own chunk plus the ``W // N`` chunks below it. That makes clean keys history-dependent,
so a rollout must compute them once per commit (``kv_cache.py``), not rebuild them per chunk.

The 128-padding rows are all-False; forward and gradients stay finite.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from .geometry import GROUP_COARSE, GROUP_CONTEXT, GROUP_GEN, GROUP_SINK


def chunk_allow_mask(
    frame: Tensor,
    chunk: Tensor,
    group: Tensor,
    N: int,
    W: int,
    sink_self_attend: bool = False,
    clean_stream: str = "self",
) -> Tensor:
    """Return the ``(S, S)`` bool allow mask; ``allow[q, k]`` is True iff query ``q`` may attend to key ``k``.

    Args:
        frame: ``(S,)`` long per-token frame index (sink = 0).
        chunk: ``(S,)`` long generation-chunk id for COARSE/GEN tokens; ``-1`` for SINK/CONTEXT.
        group: ``(S,)`` long ``GROUP_*`` code.
        N: Frames per generation chunk.
        W: Clean context window width, in frames.
        sink_self_attend: Let SINK queries attend to all SINK keys instead of only themselves. No clean
            query ever sees a GEN key.
        clean_stream: ``"self"`` keeps the clean rows self-only. ``"block_causal"`` is ACDiT's SCAM
            (arXiv 2412.07720): a CONTEXT token reads its own chunk plus the ``W // N`` chunks below it,
            and every clean row reads the SINK block. GENERATION rows are the same either way.

    Returns:
        The allow mask, on ``frame``'s device.

    Raises:
        ValueError: If ``clean_stream`` is unknown.

    Note:
        Under ``"block_causal"`` a clean key depends on earlier clean chunks, so a rollout reproduces it
        only by computing it once when its chunk is committed (``kv_cache.CleanKVCache``). A compact
        per-chunk rebuild of ``[s - W, s)`` gives a different key for the same frame; models must refuse
        that path under this rule.
    """
    S = frame.shape[0]
    device = frame.device

    g_q = group.view(S, 1)
    t_q = chunk.view(S, 1)

    g_k = group.view(1, S)
    f_k = frame.view(1, S)
    t_k = chunk.view(1, S)

    is_gen_q = g_q == GROUP_GEN

    s_q = 1 + t_q * N

    allow_sink = g_k == GROUP_SINK
    allow_context = (g_k == GROUP_CONTEXT) & (f_k >= s_q - W) & (f_k < s_q)
    allow_coarse = (g_k == GROUP_COARSE) & (t_k == t_q)
    allow_gen = (g_k == GROUP_GEN) & (t_k == t_q)

    gen_allow = allow_sink | allow_context | allow_coarse | allow_gen

    eye = torch.eye(S, dtype=torch.bool, device=device)
    non_gen_allow = eye
    if sink_self_attend:
        non_gen_allow = torch.where(g_q == GROUP_SINK, (g_k == GROUP_SINK).expand(S, S), eye)

    if clean_stream == "block_causal":
        # CONTEXT carries chunk = -1, so its chunk comes from the frame. W >= T makes the lower bound vacuous.
        c = ((frame - 1) // N).clamp(min=0)
        reach = W // N
        non_gen_allow = non_gen_allow | (g_k == GROUP_SINK)
        non_gen_allow = non_gen_allow | (
            (g_q == GROUP_CONTEXT)
            & (g_k == GROUP_CONTEXT)
            & (c.view(1, S) <= c.view(S, 1))
            & (c.view(1, S) >= c.view(S, 1) - reach)
        )
    elif clean_stream != "self":
        raise ValueError(f"clean_stream must be 'self' | 'block_causal'; got {clean_stream!r}")

    return torch.where(is_gen_q, gen_allow, non_gen_allow)


def build_chunk_blockmask(
    idx,
    N: int,
    W: int,
    device: torch.device,
    sink_self_attend: bool = False,
    clean_stream: str = "self",
) -> BlockMask:
    """Compile :func:`chunk_allow_mask` into a flex_attention ``BlockMask`` padded to a multiple of 128.

    Padded rows attend nowhere. Built once per forward and shared by all layers.

    Args:
        idx: The ``geometry.TokenIndex`` of the sequence.
        N: Frames per generation chunk.
        W: Clean context window width, in frames.
        device: Device for the compiled ``BlockMask``.
        sink_self_attend: Forwarded to :func:`chunk_allow_mask`.
        clean_stream: Forwarded to :func:`chunk_allow_mask`.

    Returns:
        The block mask, sized to the padded length.
    """
    allow = chunk_allow_mask(idx.frame, idx.chunk, idx.group, N, W, sink_self_attend, clean_stream).to(device)

    S = allow.shape[0]
    S_padded = math.ceil(S / 128) * 128
    padded = torch.zeros(S_padded, S_padded, dtype=torch.bool, device=device)
    padded[:S, :S] = allow

    def mask_fn(b, h, q_idx, kv_idx):
        return padded[q_idx, kv_idx]

    return create_block_mask(
        mask_fn, B=None, H=None, Q_LEN=S_padded, KV_LEN=S_padded, device=str(device), _compile=True
    )


__all__ = ["chunk_allow_mask", "build_chunk_blockmask"]
