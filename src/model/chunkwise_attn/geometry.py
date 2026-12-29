"""Per-token geometry for the chunkwise DiT layout: the single producer of the index tensors and cameras.

Token layout ``[ SINK | CONTEXT | GENERATION ]``, frame-major then patch-major, ``ppf`` patches per frame:

    SINK       : frame 0 only        -> 1*ppf tokens
    CONTEXT    : frames [1, T-N)     -> (T-N-1)*ppf tokens
    GENERATION : frames [1, T)       -> (T-1)*ppf tokens

An optional COARSE stream (one draft anchor per generation frame) sits before GENERATION when
``use_coarse`` is set. Frame 0 comes only from the SINK (always visible), never from CONTEXT, so no
generation chunk sees it twice.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from src.model.camera.utils import build_lifted_projection

GROUP_SINK, GROUP_CONTEXT, GROUP_COARSE, GROUP_GEN = 0, 1, 2, 3


@dataclass
class TokenIndex:
    """Per-token index bundle; every tensor is ``(S,)`` long and shared across the batch.

    Attributes:
        frame: Per-token frame index (sink = 0).
        chunk: Generation-chunk id for COARSE/GEN tokens; ``-1`` for SINK/CONTEXT.
        group: One of ``GROUP_{SINK,CONTEXT,COARSE,GEN}``.
        h_pos: In-frame grid row ``(idx % ppf) // grid_w``.
        w_pos: In-frame grid col ``(idx % ppf) % grid_w``.
        t_idx: Temporal-RoPE index (equals ``frame``).
    """

    frame: Tensor
    chunk: Tensor
    group: Tensor
    h_pos: Tensor
    w_pos: Tensor
    t_idx: Tensor


def _assemble_token_index(
    sink_frames: list[int],
    ctx_frames: list[int],
    gen_frames: list[int],
    N: int,
    ppf: int,
    grid_w: int,
    device: torch.device,
    use_coarse: bool = True,
) -> TokenIndex:
    """Assemble a :class:`TokenIndex` from the per-stream frame lists.

    Args:
        sink_frames: Frame indices of the SINK stream (normally ``[0]``).
        ctx_frames: Frame indices of the CONTEXT stream.
        gen_frames: Frame indices shared by the COARSE and GENERATION streams.
        N: Frames per generation chunk (``chunk = (f - 1) // N``).
        ppf: Patches per frame.
        grid_w: In-frame grid width.
        device: Device for the produced tensors.
        use_coarse: Emit the optional COARSE block; every model in this repository passes ``False``.

    Returns:
        The token index.
    """

    def _frames_block(frames: list[int]) -> Tensor:
        f = torch.tensor(frames, dtype=torch.long, device=device)
        return f.repeat_interleave(ppf)

    # mask.chunk_allow_mask needs no matching flag: its coarse term reads `group`.
    coarse_blocks = [_frames_block(gen_frames)] if use_coarse else []

    frame = torch.cat(
        [
            _frames_block(sink_frames),
            _frames_block(ctx_frames),
            *coarse_blocks,
            _frames_block(gen_frames),
        ]
    )

    def _const_group(n_frames: int, code: int) -> Tensor:
        return torch.full((n_frames * ppf,), code, dtype=torch.long, device=device)

    group = torch.cat(
        [
            _const_group(len(sink_frames), GROUP_SINK),
            _const_group(len(ctx_frames), GROUP_CONTEXT),
            *([_const_group(len(gen_frames), GROUP_COARSE)] if use_coarse else []),
            _const_group(len(gen_frames), GROUP_GEN),
        ]
    )

    gen_chunk = torch.tensor([(f - 1) // N for f in gen_frames], dtype=torch.long, device=device)
    gen_chunk = gen_chunk.repeat_interleave(ppf)
    sink_ctx_chunk = torch.full(
        ((len(sink_frames) + len(ctx_frames)) * ppf,), -1, dtype=torch.long, device=device
    )
    chunk = torch.cat([sink_ctx_chunk, *([gen_chunk] if use_coarse else []), gen_chunk])

    S = frame.shape[0]
    p = torch.arange(S, device=device) % ppf
    h_pos = p // grid_w
    w_pos = p % grid_w

    t_idx = frame.clone()

    return TokenIndex(frame=frame, chunk=chunk, group=group, h_pos=h_pos, w_pos=w_pos, t_idx=t_idx)


def build_token_index(
    T: int, N: int, W: int, ppf: int, grid_w: int, device: torch.device, use_coarse: bool = True
) -> TokenIndex:
    """Build the token index of the whole-clip layout.

    Args:
        T: Total frames per clip (frame 0 = clean I2V condition).
        N: Frames per generation chunk.
        W: Unused (the window lives in ``mask.py``).
        ppf: Patches per frame.
        grid_w: In-frame grid width.
        device: Device for the produced tensors.
        use_coarse: Emit the COARSE block.

    Returns:
        The token index.
    """
    del W

    sink_frames = [0]
    ctx_frames = list(range(1, T - N))
    gen_frames = list(range(1, T))
    return _assemble_token_index(
        sink_frames, ctx_frames, gen_frames, N, ppf, grid_w, device, use_coarse=use_coarse
    )


def build_chunk_token_index(
    s: int,
    f_hi: int,
    W: int,
    N: int,
    T: int,
    ppf: int,
    grid_w: int,
    device: torch.device,
    use_coarse: bool = True,
) -> TokenIndex:
    """Build the token index of one generation chunk's compact inference sequence.

    Holds only what the mask lets the chunk see: the sink, its clean window and its own GEN tokens (plus
    its COARSE anchors under ``use_coarse``). The window is ``[max(1, s - W), min(s, T - N))``; the
    ``T - N`` cap mirrors the whole-clip CONTEXT stream, so the last chunk never gets context frames the
    trained model has not seen.

    Args:
        s: Chunk start frame (``1 + t * N``).
        f_hi: Chunk end frame, exclusive.
        W: Clean context window width, in frames.
        N: Frames per generation chunk.
        T: Total frames per clip.
        ppf: Patches per frame.
        grid_w: In-frame grid width.
        device: Device for the produced tensors.
        use_coarse: Emit the COARSE block.

    Returns:
        The token index of ``[ SINK | CONTEXT(window) | GEN(chunk) ]``.
    """
    sink_frames = [0]
    ctx_frames = list(range(max(1, s - W), min(s, T - N)))
    gen_frames = list(range(s, f_hi))
    return _assemble_token_index(
        sink_frames, ctx_frames, gen_frames, N, ppf, grid_w, device, use_coarse=use_coarse
    )


def build_token_cams(
    c2w: Tensor,
    K: Tensor,
    idx: TokenIndex,
    ppf: int,
    trans_scale: float,
) -> tuple[Tensor, Tensor]:
    """Build the per-token PRoPE projection ``P`` and its inverse.

    Each token gets the lifted projection of the camera at its own frame, with the translation column
    divided by ``trans_scale``. Runs in fp32 with autocast off (``linalg.inv`` is unstable in bf16), once
    per forward.

    Args:
        c2w: ``(B, T, 4, 4)`` fp32 frame-0-rebased camera-to-world matrices.
        K: ``(B, T, 3, 3)`` fp32 intrinsics.
        idx: The token index whose ``frame`` selects each token's pose.
        ppf: Unused.
        trans_scale: Divisor of ``P[..., :3, 3]``, clamped to ``1e-6``.

    Returns:
        ``(P, P_inv)``, each ``(B, S, 4, 4)`` fp32.
    """
    del ppf

    B = c2w.shape[0]
    S = idx.frame.shape[0]
    frame = idx.frame.to(c2w.device)

    frame_b = frame[None, :].expand(B, S)
    c2w_tok = torch.gather(c2w, 1, frame_b[..., None, None].expand(B, S, 4, 4))
    K_tok = torch.gather(K, 1, frame_b[..., None, None].expand(B, S, 3, 3))

    with torch.autocast(device_type=c2w.device.type, enabled=False):
        P = build_lifted_projection(K_tok.float(), c2w_tok.float())
        scale = max(float(trans_scale), 1e-6)
        P = P.clone()
        P[..., :3, 3] = P[..., :3, 3] / scale
        P_inv = torch.linalg.inv(P)

    return P, P_inv


__all__ = [
    "GROUP_SINK",
    "GROUP_CONTEXT",
    "GROUP_COARSE",
    "GROUP_GEN",
    "TokenIndex",
    "build_token_index",
    "build_chunk_token_index",
    "build_token_cams",
]
