"""RoPE frequency tables, the camera PRoPE channel split and the real-valued RoPE modules."""

from dataclasses import dataclass

import torch
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from einops import rearrange
from torch import Tensor, nn


def build_freqs(head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> tuple[Tensor, Tensor]:
    """Build the concatenated ``[t | h | w]`` RoPE frequency tables.

    Delegates to ``diffusers.get_1d_rotary_pos_embed`` per axis and concatenates along the channel
    dim. The result is held once at model level and passed to the layers as a forward argument.

    Args:
        head_dim: Per-head channel width.
        max_seq_len: Maximum position the table will be queried at.
        theta: RoPE base frequency.

    Returns:
        ``(freqs_cos_all, freqs_sin_all)``, each ``(max_seq_len, head_dim)`` float32: the
        concatenation of the three ``[t_dim | h_dim | w_dim]`` sub-tables with
        ``repeat_interleave_real`` expansion (adjacent pairs share a frequency).
    """
    h_dim = w_dim = 2 * (head_dim // 6)
    t_dim = head_dim - h_dim - w_dim
    cos_list, sin_list = [], []
    for d_i in (t_dim, h_dim, w_dim):
        c, s = get_1d_rotary_pos_embed(
            d_i, max_seq_len, theta, use_real=True, repeat_interleave_real=True, freqs_dtype=torch.float64
        )
        cos_list.append(c)
        sin_list.append(s)

    return torch.cat(cos_list, dim=1), torch.cat(sin_list, dim=1)


@dataclass
class PRoPEConfig:
    """Channel split for one PRoPE + RoPE basis along ``head_dim``.

    Layout: ``[d_t | d_cam | d_h | d_w]`` summing to ``head_dim``. Width-zero sub-blocks are skipped
    at apply time, so a non-spatial basis (tokens that do not live on a 2D patch grid) uses
    ``d_h = d_w = 0`` and devotes the full ``head_dim - d_t`` channels to camera PRoPE.

    Invariants enforced in ``__post_init__``:
      * ``d_t + d_cam + d_h + d_w == head_dim``.
      * ``d_cam % 4 == 0`` (block-diagonal 4x4 camera projection).
      * ``d_t``, ``d_h``, ``d_w`` each non-negative and even.
      * ``d_t`` fits the temporal frequency sub-table; ``d_h`` / ``d_w`` fit theirs.

    Attributes:
        head_dim: Per-head channel width.
        d_t: Temporal RoPE width.
        d_cam: Camera PRoPE width.
        d_h: Row RoPE width.
        d_w: Column RoPE width.
    """

    head_dim: int
    d_t: int
    d_cam: int
    d_h: int
    d_w: int

    def __post_init__(self):
        total = self.d_t + self.d_cam + self.d_h + self.d_w
        assert total == self.head_dim, (
            f"PRoPEConfig widths must sum to head_dim={self.head_dim}; got {total} "
            f"(d_t={self.d_t}, d_cam={self.d_cam}, d_h={self.d_h}, d_w={self.d_w})"
        )
        assert self.d_cam % 4 == 0, f"d_cam must be % 4 == 0; got {self.d_cam}"

        for name, val in (("d_t", self.d_t), ("d_h", self.d_h), ("d_w", self.d_w)):
            assert val >= 0 and val % 2 == 0, f"{name} must be non-negative and even; got {val}"

        h_dim_table = 2 * (self.head_dim // 6)
        t_dim_table = self.head_dim - 2 * h_dim_table
        assert self.d_t <= t_dim_table, f"d_t {self.d_t} exceeds temporal sub-table width {t_dim_table}"
        assert self.d_h <= h_dim_table, f"d_h {self.d_h} exceeds h sub-table width {h_dim_table}"
        assert self.d_w <= h_dim_table, f"d_w {self.d_w} exceeds w sub-table width {h_dim_table}"

    @staticmethod
    def swa_default(head_dim: int, rerope_last_k_temporal: int) -> "PRoPEConfig":
        """Build the default split of the DiT self-attention layers.

        ``d_h = d_w = 2 * (head_dim // 6)``; the remaining ``dc`` channels split into
        ``d_cam = rerope_last_k_temporal`` (camera PRoPE) and ``d_t = dc - d_cam`` (temporal RoPE).
        """
        d_h = d_w = 2 * (head_dim // 6)
        dc = head_dim - 2 * d_h
        d_cam = int(rerope_last_k_temporal)
        d_t = dc - d_cam
        return PRoPEConfig(head_dim=head_dim, d_t=d_t, d_cam=d_cam, d_h=d_h, d_w=d_w)

    @staticmethod
    def spatial(head_dim: int) -> "PRoPEConfig":
        """Build a split with spatial RoPE and camera PRoPE but no temporal RoPE.

        Splits ``head_dim`` as ``d_t = 0``, ``d_h = d_w = 2 * (head_dim // 6)``,
        ``d_cam = head_dim - 2 * d_h``.

        Raises:
            ValueError: If ``d_cam < 4`` or ``d_cam`` is not divisible by 4 (the 4x4 block-diagonal
                requires both).
        """
        d_h = d_w = 2 * (head_dim // 6)
        d_cam = head_dim - 2 * d_h

        if d_cam < 4 or d_cam % 4 != 0:
            raise ValueError(
                f"PRoPEConfig.spatial requires d_cam={d_cam} to be >=4 and divisible by 4 "
                f"(head_dim={head_dim})."
            )

        return PRoPEConfig(head_dim=head_dim, d_t=0, d_cam=d_cam, d_h=d_h, d_w=d_w)

    @staticmethod
    def non_spatial(head_dim: int, rerope_last_k_temporal: int) -> "PRoPEConfig":
        """Build a split without h/w RoPE: all non-temporal channels carry camera PRoPE.

        Shares ``d_t`` with :py:meth:`swa_default` (same ``rerope_last_k_temporal``) so the temporal
        RoPE is coherent between the two bases; ``d_cam`` absorbs everything else. Small head dims
        cannot fit the configured camera width plus temporal channels; ``d_t`` clamps to 0 there and
        the whole head becomes camera PRoPE.
        """
        h_dim_table = 2 * (head_dim // 6)
        dc = head_dim - 2 * h_dim_table
        d_t = max(dc - int(rerope_last_k_temporal), 0)
        d_cam = head_dim - d_t
        return PRoPEConfig(head_dim=head_dim, d_t=d_t, d_cam=d_cam, d_h=0, d_w=0)

    @staticmethod
    def no_prope(head_dim: int) -> "PRoPEConfig":
        """Build the PRoPE-free split: no camera channels, the freed budget on temporal RoPE.

        ``d_h = d_w = 2 * (head_dim // 6)`` (same 2D spatial split as the other bases), ``d_cam = 0``,
        and the remaining ``d_t = head_dim - d_h - d_w`` channels carry temporal RoPE, filling the
        temporal sub-table exactly. :py:func:`apply_prope_rope` skips the camera block when
        ``cfg.d_cam == 0``, so ``cam_matrix`` may be ``None``.
        """
        d_h = d_w = 2 * (head_dim // 6)
        d_t = head_dim - d_h - d_w
        return PRoPEConfig(head_dim=head_dim, d_t=d_t, d_cam=0, d_h=d_h, d_w=d_w)


def _rope_1d(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply a 1D rotary position embedding to the last dim of ``x``.

    ``x`` is ``(..., D)`` with ``D`` even; ``cos`` / ``sin`` are broadcastable to ``(..., D/2)``
    (frequency tables already indexed by position). Adjacent dims ``(x[..., 0::2], x[..., 1::2])``
    are paired and rotated. The rotation runs in float64 (float32 on MPS, which lacks float64) and
    is cast back to ``x.dtype``, so a bf16 input does not lose the rotation's precision.
    """
    compute_dtype = torch.float32 if x.device.type == "mps" else torch.float64
    x_pairs = rearrange(x, "... (p t) -> ... p t", t=2).to(compute_dtype)
    x1, x2 = x_pairs[..., 0], x_pairs[..., 1]
    cos = cos.to(compute_dtype)
    sin = sin.to(compute_dtype)

    out = torch.empty_like(x, dtype=compute_dtype)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.to(x.dtype)


def _apply_cam_blockdiag(x: Tensor, mat: Tensor) -> Tensor:
    """Apply the 4x4 ``mat`` block-diagonally to the last dim of ``x``.

    Args:
        x: ``(B, S, H, D)`` with ``D`` divisible by 4.
        mat: ``(B, S, 4, 4)`` (shared across heads) or ``(B, S, H, 4, 4)`` (one camera per token
            and head). Cast to ``x.dtype``.

    Returns:
        ``(B, S, H, D)`` transformed tensor.
    """
    xb = rearrange(x, "b s h (n c) -> b s h n c", c=4)

    if mat.ndim == 4:
        out = torch.einsum("bsij,bshnj->bshni", mat.to(x.dtype), xb)
    elif mat.ndim == 5:
        out = torch.einsum("bshij,bshnj->bshni", mat.to(x.dtype), xb)
    else:
        raise ValueError(
            f"_apply_cam_blockdiag: mat must be (B, S, 4, 4) or (B, S, H, 4, 4); got shape {tuple(mat.shape)}"
        )

    return rearrange(out, "b s h n c -> b s h (n c)")


def apply_prope_rope(
    x: Tensor,
    cam_matrix: Tensor,
    t_idx: Tensor,
    freqs: tuple[Tensor, Tensor],
    cfg: PRoPEConfig,
    h_pos: Tensor | None = None,
    w_pos: Tensor | None = None,
) -> Tensor:
    """Apply camera PRoPE and temporal / 2D RoPE to ``x`` using the channel split of ``cfg``.

    Width-zero sub-blocks are skipped.

    Args:
        x: ``(B, S, H, head_dim)`` query or key tensor.
        cam_matrix: ``(B, S, 4, 4)`` (shared across heads) or ``(B, S, H, 4, 4)`` (per head), applied
            to the ``d_cam`` channels block-diagonally on groups of 4. May be ``None`` when
            ``cfg.d_cam == 0``.
        t_idx: ``(B, S)`` long per-token frame index for the temporal RoPE.
        freqs: ``(freqs_cos_all, freqs_sin_all)`` tables built by :py:func:`build_freqs`. The
            sub-table layout along the channel axis is ``[t_table | h_table | w_table]`` with widths
            ``[head_dim - 4*(head_dim//6), 2*(head_dim//6), 2*(head_dim//6)]``.
        cfg: Channel split of this rotation; ``cfg.head_dim`` must match ``x.shape[-1]``.
        h_pos: ``(S,)`` long per-token grid row; required when ``cfg.d_h > 0``.
        w_pos: ``(S,)`` long per-token grid column; required when ``cfg.d_w > 0``.

    Returns:
        ``(B, S, H, head_dim)`` rotated tensor in the ``cfg`` channel layout.
    """
    head_dim = x.shape[-1]
    assert head_dim == cfg.head_dim, f"x last dim {head_dim} != cfg.head_dim {cfg.head_dim}"

    freqs_cos, freqs_sin = freqs
    h_dim_table = w_dim_table = 2 * (head_dim // 6)
    t_dim_table = head_dim - h_dim_table - w_dim_table

    off_cam = cfg.d_t
    off_h = off_cam + cfg.d_cam
    off_w = off_h + cfg.d_h

    parts: list[Tensor] = []

    # Temporal RoPE on the first d_t channels (slice the temporal sub-table).
    if cfg.d_t > 0:
        x_t = x[..., : cfg.d_t]
        t_cos = freqs_cos[t_idx][..., : cfg.d_t][..., 0::2].to(x_t.dtype).unsqueeze(2)
        t_sin = freqs_sin[t_idx][..., : cfg.d_t][..., 0::2].to(x_t.dtype).unsqueeze(2)
        parts.append(_rope_1d(x_t, t_cos, t_sin))

    # Camera PRoPE on the next d_cam channels (4x4 block-diagonal).
    if cfg.d_cam > 0:
        x_cam = x[..., off_cam:off_h]
        parts.append(_apply_cam_blockdiag(x_cam, cam_matrix))

    # h-RoPE on the next d_h channels (h-sub-table starts at col t_dim_table).
    if cfg.d_h > 0:
        assert h_pos is not None, "h_pos required when cfg.d_h > 0"
        x_h = x[..., off_h:off_w]
        h_cos_full = freqs_cos[:, t_dim_table : t_dim_table + h_dim_table]
        h_sin_full = freqs_sin[:, t_dim_table : t_dim_table + h_dim_table]
        h_cos = h_cos_full[h_pos][:, : cfg.d_h][..., 0::2].to(x_h.dtype)[None, :, None, :]
        h_sin = h_sin_full[h_pos][:, : cfg.d_h][..., 0::2].to(x_h.dtype)[None, :, None, :]
        parts.append(_rope_1d(x_h, h_cos, h_sin))

    # w-RoPE on the last d_w channels (w-sub-table at the tail).
    if cfg.d_w > 0:
        assert w_pos is not None, "w_pos required when cfg.d_w > 0"
        x_w = x[..., off_w:]
        w_cos_full = freqs_cos[:, t_dim_table + h_dim_table : t_dim_table + h_dim_table + w_dim_table]
        w_sin_full = freqs_sin[:, t_dim_table + h_dim_table : t_dim_table + h_dim_table + w_dim_table]
        w_cos = w_cos_full[w_pos][:, : cfg.d_w][..., 0::2].to(x_w.dtype)[None, :, None, :]
        w_sin = w_sin_full[w_pos][:, : cfg.d_w][..., 0::2].to(x_w.dtype)[None, :, None, :]
        parts.append(_rope_1d(x_w, w_cos, w_sin))

    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


# Real-valued RoPE1D / RoPE2D modules. Value-equivalent to the complex (``torch.view_as_complex``)
# Wan RoPE: same ``theta^{-2i/dim}`` frequencies and the same adjacent-pair layout.


def _rope_cos_sin(positions: Tensor, rotary_dim: int, theta: float = 10000.0) -> tuple[Tensor, Tensor]:
    """Return real cos/sin rotation tables for a 1D RoPE axis.

    Follows the ``wan.modules.model.rope_params`` convention: frequency ``theta^{-2i/rotary_dim}``
    for pair ``i``, rotation angle ``position * frequency``. The rotation pairs adjacent channels
    ``(x[2i], x[2i+1])``, so the returned width is half ``rotary_dim``.

    Args:
        positions: ``(P,)`` integer positions to tabulate.
        rotary_dim: Even channel count the rotation spans.
        theta: RoPE base.

    Returns:
        ``(cos, sin)`` each ``(P, rotary_dim // 2)`` (float64; cast at use).
    """
    inv_freq = theta ** (
        -torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim
    )  # (rotary_dim//2,)
    ang = positions.to(torch.float64)[:, None] * inv_freq[None, :]  # (P, rotary_dim // 2)
    return ang.cos(), ang.sin()


class RoPE1D(nn.Module):
    """Real-valued 1D RoPE on the leading ``rotary_dim`` channels, indexed by integer position.

    Rotates ``x[..., :rotary_dim]`` by a per-token frame index (write frame for keys, target frame
    for queries) and leaves the trailing ``head_dim - rotary_dim`` channels (the pose subspace)
    untouched.

    Args:
        rotary_dim: Even number of leading channels to rotate.
        max_len: Largest position the table covers.
        theta: RoPE base.
    """

    def __init__(self, rotary_dim: int, max_len: int = 1024, theta: float = 10000.0):
        super().__init__()
        assert rotary_dim > 0 and rotary_dim % 2 == 0, (
            f"rotary_dim must be positive and even; got {rotary_dim}"
        )
        self.rotary_dim = int(rotary_dim)
        cos, sin = _rope_cos_sin(torch.arange(max_len), self.rotary_dim, theta)
        # Plain fp32 attributes rather than buffers, so ``.to(bf16)`` cannot down-cast the frequency
        # table; the rotation itself runs in fp64 inside ``_rope_1d``. Moved to device in forward.
        self.rope_cos = cos.float()
        self.rope_sin = sin.float()

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        """Rotate ``x`` ``(B, S, H, head_dim)`` by per-token ``positions`` ``(B, S)`` long."""
        cos = self.rope_cos.to(x.device)[positions][:, :, None, :]  # (B, S, 1, rotary_dim // 2)
        sin = self.rope_sin.to(x.device)[positions][:, :, None, :]
        xr = _rope_1d(x[..., : self.rotary_dim], cos, sin)
        return torch.cat([xr, x[..., self.rotary_dim :]], dim=-1)


class RoPE2D(nn.Module):
    """Real-valued 2D spatial RoPE over a fixed ``(h, w)`` patch grid.

    Uses Wan's 3D ``[F | H | W]`` channel split with the frame axis pinned at position 0 (identity),
    so only the H/W channels rotate, by the patch's row and column.

    Args:
        head_dim: Per-head channel width.
        grid_hw: ``(H, W)`` patch grid; tokens are row-major (H outer, W inner).
        theta: RoPE base.
    """

    def __init__(self, head_dim: int, grid_hw: tuple[int, int], theta: float = 10000.0):
        super().__init__()
        d = int(head_dim)
        h, w = int(grid_hw[0]), int(grid_hw[1])
        c = d // 2
        # Pair widths follow the Wan split over the head_dim // 2 pairs.
        n_f, n_h, n_w = c - 2 * (c // 3), c // 3, c // 3
        h_pos = torch.arange(h).repeat_interleave(w)  # (h*w,) row-major: H outer, W inner
        w_pos = torch.arange(w).repeat(h)  # (h*w,)
        # F block: position 0 -> identity rotation regardless of frequency.
        cos = [torch.ones(h * w, n_f, dtype=torch.float64)]
        sin = [torch.zeros(h * w, n_f, dtype=torch.float64)]
        # H, W blocks: Wan's sub-dim is 2*(d//6); take the first n_h / n_w pairs.
        cos_h, sin_h = _rope_cos_sin(h_pos, 2 * (d // 6), theta)
        cos_w, sin_w = _rope_cos_sin(w_pos, 2 * (d // 6), theta)
        cos += [cos_h[:, :n_h], cos_w[:, :n_w]]
        sin += [sin_h[:, :n_h], sin_w[:, :n_w]]
        self.rope_cos = torch.cat(cos, dim=-1).float()  # (h*w, head_dim // 2)
        self.rope_sin = torch.cat(sin, dim=-1).float()

    def forward(self, x: Tensor) -> Tensor:
        """Rotate ``x`` ``(B, h*w, H, head_dim)`` per patch; the shape is unchanged."""
        cos = self.rope_cos.to(x.device)[None, :, None, :]  # (1, h*w, 1, head_dim // 2)
        sin = self.rope_sin.to(x.device)[None, :, None, :]
        return _rope_1d(x, cos, sin)
