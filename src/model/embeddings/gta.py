"""GTA (Geometric Transform Attention) warps for the slot-memory read.

GTA (Miyato et al., ICLR 2024) in a factored form for the ``fla.chunk_gsa`` slot read, exact because the
read is linear in the value:

    write:  v_tau <- rho(g_tau)^-1 v_tau          (canonicalize each frame's content to a common frame)
    kernel: o_i = softmax(scale q_i hk) @ hv      (unchanged; hv accumulates canonicalized values)
    read:   o_i <- rho(g_i) o_i                   (re-pose the read output into the query frame)

``rho`` is the SE(3) camera extrinsic (4x4). Only the leading ``se3_dim`` channels are warped
(block-diagonal over groups of 4), and the translation column is scaled by a per-layer learnable
``trans_coeff`` (GTA's ``scale_mask``). The optional score-side warp (``gta_qk_warp``) is described in
:func:`warp_query`; slot selection still uses the raw address.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .rope import _apply_cam_blockdiag


def scale_mask(trans_coeff: Tensor | float, device, dtype=torch.float32) -> Tensor:
    """Return GTA's ``scale_mask``, a 4x4 multiplier that scales only the SE(3) translation column.

    Built with ``cat`` (no in-place index assignment) so a learnable ``trans_coeff`` gets a clean gradient.

    Args:
        trans_coeff: Translation scaling ``tc`` (scalar or 0-d tensor).
        device: Device of the result.
        dtype: Dtype of the result.

    Returns:
        ``[[1,1,1,tc],[1,1,1,tc],[1,1,1,tc],[0,0,0,1]]``, shape ``(4, 4)``.
    """
    if not torch.is_tensor(trans_coeff):
        trans_coeff = torch.tensor(trans_coeff, device=device, dtype=dtype)

    tc = trans_coeff.to(device=device, dtype=dtype).reshape(())
    col = tc * torch.ones(3, 1, device=device, dtype=dtype)
    top = torch.cat([torch.ones(3, 3, device=device, dtype=dtype), col], dim=-1)  # (3, 4)
    bot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device, dtype=dtype)  # (1, 4)
    return torch.cat([top, bot], dim=0)  # (4, 4)


def se3_value_reps(c2w: Tensor) -> tuple[Tensor, Tensor]:
    """Return the per-frame SE(3) representations in fp32, without the ``trans_coeff`` mask.

    Args:
        c2w: ``(B, T, 4, 4)`` per-frame, frame-0-rebased camera-to-world.

    Returns:
        ``(rep_write, rep_read)``, each ``(B, T, 4, 4)`` fp32. ``rep_write = inv(c2w)`` canonicalizes
        a frame's value at write; ``rep_read = c2w`` re-poses the read output into the query frame.
    """
    c = c2w.float()
    return torch.linalg.inv(c), c


def pose_code(c2w: Tensor, width: int) -> Tensor:
    """Return the pose code stored in the trailing value channels of the slot memory.

    Args:
        c2w: ``(..., 4, 4)`` camera-to-world matrices.
        width: Code width (``value_pose_channels``), at least 10.

    Returns:
        ``(..., width)`` fp32: translation (3), first two rotation columns (6), a constant 1, zero padding.
    """
    c = c2w.float()
    code = torch.cat([c[..., :3, 3], c[..., :3, 0], c[..., :3, 1], torch.ones_like(c[..., :1, 3])], dim=-1)
    return torch.nn.functional.pad(code, (0, int(width) - 10))


def to_token_reps(rep_frame: Tensor, tpf: int, target_frames: Tensor | None = None) -> Tensor:
    """Expand per-frame representations to per-token ones in the frame-major ``(t p)`` token layout.

    Args:
        rep_frame: ``(B, T, 4, 4)`` per-frame matrices.
        tpf: Tokens per frame.
        target_frames: ``(B, T)`` target frame per position (read path); None uses each frame's own
            matrix in order (write path).

    Returns:
        ``(B, T*tpf, 4, 4)`` per-token matrices.
    """
    if target_frames is not None:
        idx = target_frames[:, :, None, None].expand(-1, -1, 4, 4)
        rep_frame = torch.gather(rep_frame, 1, idx)

    return rep_frame.repeat_interleave(tpf, dim=1)


def warp_key_or_value(v: Tensor, rep_write_tok: Tensor, trans_coeff: Tensor | float, se3_dim: int) -> Tensor:
    """Canonicalize the leading ``se3_dim`` value channels at write (block-diagonal SE(3)).

    Args:
        v: ``(B, S, H, head_dim)`` content values fed to the kernel.
        rep_write_tok: ``(B, S, 4, 4)`` per-token ``inv(c2w)`` of each token's write frame.
        trans_coeff: Per-layer translation scaling (learnable scalar).
        se3_dim: Number of leading channels to warp (divisible by 4); the rest pass through.

    Returns:
        ``v`` with its leading ``se3_dim`` channels warped.
    """
    # The block matmul runs in v.dtype (bf16 in training): _apply_cam_blockdiag casts mat to it.
    mat = rep_write_tok * scale_mask(trans_coeff, rep_write_tok.device)
    v_se3 = _apply_cam_blockdiag(v[..., :se3_dim], mat)
    return torch.cat([v_se3, v[..., se3_dim:]], dim=-1)


def unwarp_output(o: Tensor, rep_read_tok: Tensor, trans_coeff: Tensor | float, se3_dim: int) -> Tensor:
    """Re-pose the leading ``se3_dim`` channels of the read output into the query frame at read.

    Args:
        o: ``(B, S, H, head_dim)`` raw read output (before ``g_norm`` / ``o_proj``).
        rep_read_tok: ``(B, S, 4, 4)`` per-token ``c2w`` of each token's target frame.
        trans_coeff: Per-layer translation scaling (must match ``warp_key_or_value``).
        se3_dim: Number of leading channels warped at write (must match ``warp_key_or_value``).

    Returns:
        ``o`` with its leading ``se3_dim`` channels re-posed.
    """
    mat = rep_read_tok * scale_mask(trans_coeff, rep_read_tok.device)
    o_se3 = _apply_cam_blockdiag(o[..., :se3_dim], mat)
    return torch.cat([o_se3, o[..., se3_dim:]], dim=-1)


def warp_query(q: Tensor, rep_read_tok: Tensor, trans_coeff: Tensor | float, se3_dim: int) -> Tensor:
    """Warp the leading ``se3_dim`` read-query channels with the transposed camera (GTA score side).

    Applies ``(rho(g_i) * scale_mask)^T`` (``rho(g_i) = c2w`` of the query's target frame). The
    transpose makes the score invariant to the reference frame: paired with the un-transposed key
    warp ``warp_key_or_value(k, rep_write_tok, ...)`` the slot score depends only on the relative
    camera ``g_i g_tau^-1`` and collapses to the raw ``q k`` match when query and key share a frame
    (``(c2w * M)(inv(c2w) * M) = I`` for any ``trans_coeff``).

    Args:
        q: ``(B, S, H, head_dim)`` read queries (post ``q_norm`` / SiLU).
        rep_read_tok: ``(B, S, 4, 4)`` per-token ``c2w`` of each token's target frame.
        trans_coeff: Per-layer translation scaling (shared with the value/key warp).
        se3_dim: Number of leading channels warped (must match the key warp).

    Returns:
        ``q`` with its leading ``se3_dim`` channels warped.
    """
    mat = (rep_read_tok * scale_mask(trans_coeff, rep_read_tok.device)).transpose(-2, -1)
    q_se3 = _apply_cam_blockdiag(q[..., :se3_dim], mat)
    return torch.cat([q_se3, q[..., se3_dim:]], dim=-1)
