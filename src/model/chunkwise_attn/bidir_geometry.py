"""Token index and attention mask of the bidirectional ``[ SINK | GENERATION ]`` layout (``DiTBidir``).

    SINK       : frame 0 only    -> 1*ppf tokens      (clean I2V condition, t = 0)
    GENERATION : frames [1, T)   -> (T-1)*ppf tokens  (all noised at one shared level)

Allow rules:

    gen  -> SINK and every GEN token
    sink -> the whole SINK block (``sink_self_attend``), or itself only (default)

The sink never sees GEN keys, so the clean anchor stays free of noise. Without ``sink_self_attend`` frame
0's patches never mix: the anchor is processed as a per-patch MLP.

The mask is an index predicate over Python ints: it captures no tensor and allocates no ``(S, S)`` bool
intermediate.
"""

from __future__ import annotations

import math

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from .geometry import GROUP_GEN, GROUP_SINK, TokenIndex

__all__ = ["build_bidir_token_index", "build_bidir_blockmask"]


def build_bidir_token_index(T: int, ppf: int, grid_w: int, device: torch.device) -> TokenIndex:
    """Build the token index of the whole-clip ``[ SINK | GENERATION ]`` layout.

    ``chunk`` is ``-1`` on the SINK and ``0`` on every GENERATION token; nothing reads it here.

    Args:
        T: Total latent frames per clip (frame 0 = clean I2V condition).
        ppf: Patches per frame.
        grid_w: In-frame grid width.
        device: Device for the produced tensors.

    Returns:
        The token index, ``S = T * ppf``.
    """
    sink_frames = torch.zeros(1, dtype=torch.long, device=device)
    gen_frames = torch.arange(1, T, dtype=torch.long, device=device)

    frame = torch.cat([sink_frames, gen_frames]).repeat_interleave(ppf)
    group = torch.cat(
        [
            torch.full((ppf,), GROUP_SINK, dtype=torch.long, device=device),
            torch.full(((T - 1) * ppf,), GROUP_GEN, dtype=torch.long, device=device),
        ]
    )
    chunk = torch.cat(
        [
            torch.full((ppf,), -1, dtype=torch.long, device=device),
            torch.zeros((T - 1) * ppf, dtype=torch.long, device=device),
        ]
    )

    p = torch.arange(frame.shape[0], device=device) % ppf
    return TokenIndex(
        frame=frame, chunk=chunk, group=group, h_pos=p // grid_w, w_pos=p % grid_w, t_idx=frame.clone()
    )


def build_bidir_blockmask(
    S: int, sink_end: int, device: torch.device, sink_self_attend: bool = False
) -> BlockMask:
    """Compile the bidirectional allow rules into a flex_attention ``BlockMask`` padded to a multiple of 128.

    The attention zero-pads q/k/v to that boundary, hence the ``kv < S`` term; padded rows attend nowhere.

    Args:
        S: Unpadded sequence length, ``T * ppf``.
        sink_end: Index one past the last SINK token.
        device: Device for the compiled ``BlockMask``.
        sink_self_attend: Let SINK queries attend to all SINK keys instead of only themselves.

    Returns:
        The block mask, sized to the padded length.
    """
    S_padded = math.ceil(S / 128) * 128

    def mask_fn(b, h, q_idx, kv_idx):
        real = (q_idx < S) & (kv_idx < S)
        sink_ok = (kv_idx < sink_end) if sink_self_attend else (q_idx == kv_idx)
        return real & ((q_idx >= sink_end) | sink_ok)

    return create_block_mask(
        mask_fn, B=None, H=None, Q_LEN=S_padded, KV_LEN=S_padded, device=str(device), _compile=True
    )
