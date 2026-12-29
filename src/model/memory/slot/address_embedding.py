"""Geometry-address embedders: camera geometry to write keys and read queries.

:class:`AddressEmbedder` embeds per-patch plucker rays (Fourier lift, learned spatial code, MLP) at the
content frame rate. :class:`PluckerEncoder` is a small causal 3D conv encoder mirroring the Wan-VAE
``Encoder3d``: it folds the full pixel-rate ray field ``(B, 6, PT, R, R)`` onto the content grid
``(B, C, T, gh, gw)`` the way the content was compressed. :class:`PoseDecoder` reads the pose back out of
an address for the auxiliary address-supervision loss.
"""

import math
from typing import Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from src.model.camera.plucker import compute_plucker_tokens, get_rays_normalized

__all__ = ["PluckerEncoder", "AddressEmbedder", "PoseDecoder", "tile_ray_code"]


def tile_ray_code(
    c2w: Tensor,
    K: Tensor,
    grid_hw: tuple[int, int],
    tiles: tuple[int, int],
    depths: tuple[float, float] = (4.0, 16.0),
) -> Tensor:
    """Return the per-tile ray code ``(B, V, K, 9)``.

    Each code is ``[mean unit ray of tile k, o + depths[0] d_k, o + depths[1] d_k]``. Tiles follow
    ``tile_patch_perm`` order; units are the cameras' own, so callers scale the footprints.
    """
    B, V = c2w.shape[:2]
    gh, gw = grid_hw
    rows, cols = tiles
    o, d = get_rays_normalized(K.float(), c2w.float(), gh, gw, c2w.device)  # (B, V, gh*gw, 3)
    d = d.view(B, V, rows, gh // rows, cols, gw // cols, 3).mean(dim=(3, 5)).flatten(2, 3)  # (B, V, K, 3)
    d = F.normalize(d, dim=-1)
    o = o[:, :, :1]  # camera center
    return torch.cat([d, o + depths[0] * d, o + depths[1] * d], dim=-1)


class PoseDecoder(nn.Module):
    """Per-head linear read-out of camera pose from a geometry address (the ``train.lambda_addr_*`` loss).

    Each pose is ``[t / origin_scale (3), R[:,0] (3), R[:,1] (3)]``, a 6D rotation whose columns average
    linearly. The decoder is linear by design: a slot key is a convex combination of the addresses routed
    into it, so the decoded slot key is the matching combination of poses. It takes no weight decay and is
    kept in fp32.

    Args:
        num_heads: Heads (one decoder each).
        pose_dim: Address width per head.
        n_poses: Poses per address token (the temporal fold group).
    """

    def __init__(self, num_heads: int, pose_dim: int, n_poses: int):
        super().__init__()
        self.n_poses = int(n_poses)
        out = self.n_poses * 9
        self.weight = nn.Parameter(torch.empty(num_heads, pose_dim, out))
        self.bias = nn.Parameter(torch.zeros(num_heads, out))
        for h in range(num_heads):
            nn.init.xavier_uniform_(self.weight.data[h])

        for p in self.parameters():
            p._no_weight_decay = True

    def _apply(self, fn, recurse: bool = True):
        # Keep the decoder fp32 after the model-wide .to(bf16): a bf16 update would round away.
        ret = super()._apply(fn, recurse=recurse)
        with torch.no_grad():
            for p in self.parameters(recurse=False):
                if p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.float()

        return ret

    def forward(self, addr: Tensor) -> Tensor:
        """Decode addresses ``(..., H, pose_dim)`` to poses ``(..., H, n_poses, 9)`` (fp32)."""
        y = torch.einsum("...hd,hdo->...ho", addr.float(), self.weight) + self.bias
        return y.unflatten(-1, (self.n_poses, 9))


class AddressEmbedder(nn.Module):
    """Embed ``[plucker (6), spatial_code]`` to a ``(num_heads, head_dim)`` geometry address.

    The learned per-patch spatial code tells a frame's ``ppf`` patches apart (their rays are near-identical
    at a narrow FOV).

    Args:
        num_heads: Heads of the address.
        head_dim: Address width per head.
        ppf: Patches per frame.
        spatial_dim: Width of the learned per-patch spatial code.
        hidden: Hidden width of the MLP.
        fourier_bands: Fourier-lift bands on the plucker channels (0 = raw rays).
    """

    fourier_freqs: Tensor

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        ppf: int,
        spatial_dim: int,
        hidden: int = 128,
        fourier_bands: int = 0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.spatial_code = nn.Parameter(torch.zeros(ppf, spatial_dim))
        nn.init.normal_(self.spatial_code, std=0.02)

        # Fixed Fourier lift so the address resolves the small pose deltas a linear map collapses.
        self.fourier_bands = int(fourier_bands)
        if self.fourier_bands > 0:
            freqs = (2.0 ** torch.arange(self.fourier_bands)) * math.pi  # (bands,)
            self.register_buffer("fourier_freqs", freqs, persistent=False)
            in_dim = 6 * (1 + 2 * self.fourier_bands) + spatial_dim
        else:
            in_dim = 6 + spatial_dim

        out_dim = num_heads * head_dim
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, plucker: Tensor) -> Tensor:
        """Embed plucker rays ``(B, T, ppf, 6)`` to addresses ``(B, T, ppf, H, d)``."""
        code = self.spatial_code.expand(*plucker.shape[:-1], -1)  # (B, T, ppf, spatial_dim)

        if self.fourier_bands > 0:
            proj = plucker.unsqueeze(-1) * self.fourier_freqs.to(plucker.dtype)  # (..., 6, bands)
            feat = torch.cat([plucker, proj.sin().flatten(-2), proj.cos().flatten(-2)], dim=-1)
        else:
            feat = plucker

        e = self.net(torch.cat([feat, code], dim=-1))
        return rearrange(e, "... (h d) -> ... h d", h=self.num_heads)


class _RMSNorm3d(nn.Module):
    """Channel-wise RMS norm for ``(B, C, T, H, W)`` (as Wan-VAE ``RMS_norm`` with ``images=False``)."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim, 1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=1) * self.scale * self.gamma.to(x.dtype)


class _CausalConv3d(nn.Module):
    """3D conv, causal in time (left-pad ``kt - 1``), symmetric in space; optional stride-2 downsamples.

    ``t_stride=2`` maps ``T -> floor((T-1)/2)+1``; ``s_stride=2`` halves ``H, W`` with Wan's asymmetric pad.
    """

    def __init__(
        self, in_ch: int, out_ch: int, kt: int = 3, ks: int = 3, t_stride: int = 1, s_stride: int = 1
    ):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, (kt, ks, ks), stride=(t_stride, s_stride, s_stride))
        self.kt, self.ks, self.s_stride = kt, ks, s_stride

    def forward(self, x: Tensor) -> Tensor:
        if self.s_stride == 2:
            sp = (0, 1, 0, 1)  # F.pad order: (W_l, W_r, H_l, H_r)
        else:
            p = self.ks // 2
            sp = (p, p, p, p)

        x = F.pad(x, (*sp, self.kt - 1, 0))  # left-pad time only: causal
        return self.conv(x)


class _ResBlock(nn.Module):
    """Pre-norm residual block ``[RMS, SiLU, conv] x2 + shortcut`` (tiny Wan ``ResidualBlock``)."""

    def __init__(self, in_ch: int, out_ch: int, kt: int = 3):
        super().__init__()
        self.norm1 = _RMSNorm3d(in_ch)
        self.conv1 = _CausalConv3d(in_ch, out_ch, kt=kt, ks=3)
        self.norm2 = _RMSNorm3d(out_ch)
        self.conv2 = _CausalConv3d(out_ch, out_ch, kt=kt, ks=3)
        self.short = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.short(x)


class PluckerEncoder(nn.Module):
    """Fold the pixel-rate plucker ray field onto the content grid (a small causal Wan ``Encoder3d``).

    ``(B, 6, PT, in_res, in_res) -> (B, out_ch, T, gh, gw)`` with ``log2(in_res / gh)`` stride-2 spatial
    downsamples and ``log2(temporal_reduction)`` causal stride-2 temporal ones on the first stages.

    Args:
        out_ch: Output channels (typically the model ``dim``).
        grid: Content patch grid ``(gh, gw)``.
        in_ch: Input channels (6 for plucker).
        base: Base width; stage widths are ``base * [1, 2, 4, 4, ...]``.
        num_res_blocks: Residual blocks per spatial stage.
        temporal_reduction: Temporal fold factor (power of two; 4 for Wan latents, 1 in pixel space).
        in_res: Pixel resolution the rays are cast at.
        fourier_bands: Lift bands in ``plucker`` mode (0 = raw rays).
        input_mode: ``plucker`` lifts the 6 plucker channels; ``origin_dir`` appends NeRF gammas of
            ``o / origin_scale`` and the unit direction (both in ~[-1, 1], so band 0 is injective);
            ``footprint`` appends the points ``(o + lambda d) / origin_scale`` at ``footprint_depths``, so
            rays onto the same place get close inputs.
        origin_bands: ``origin_dir``: bands for the normalized origin.
        dir_bands: ``origin_dir``: bands for the unit direction.
        origin_scale: Divisor bringing origins into ~[-1, 1].
        footprint_depths: ``footprint``: depths along the ray, in the units of the cameras received.
        footprint_bands: ``footprint``: bands on the footprint and direction channels (0 = raw).
        temporal_kt: Temporal kernel width of the causal convs; None = 3 when folding, 1 in pixel mode;
            ``"fold"`` = 2 on the strided temporal downsamples and 1 elsewhere, so an address sees exactly
            its own fold group.
        lift_fp32: Compute the Fourier lift in fp32 (bf16 loses phase precision at the top bands).
        norm_moments: Normalize the origins by ``origin_scale`` before the moment cross product.
    """

    stages: list[list[nn.Module]]
    fourier_freqs: Tensor
    origin_freqs: Tensor
    dir_freqs: Tensor

    def __init__(
        self,
        out_ch: int,
        grid: tuple[int, int],
        in_ch: int = 6,
        base: int = 64,
        num_res_blocks: int = 1,
        temporal_reduction: int = 4,
        in_res: int = 64,
        fourier_bands: int = 0,
        input_mode: Literal["plucker", "origin_dir"] = "plucker",
        origin_bands: int = 8,
        dir_bands: int = 4,
        origin_scale: float = 16.0,
        temporal_kt: int | None = None,
        lift_fp32: bool = False,
        norm_moments: bool = False,
        footprint_depths: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0),
        footprint_bands: int = 0,
    ):
        super().__init__()
        self.lift_fp32 = bool(lift_fp32)
        self.norm_moments = bool(norm_moments)
        gh, gw = grid
        assert gh == gw, f"square patch grid assumed, got {grid}"
        n_spatial = int(round(math.log2(in_res / gh)))
        assert 2**n_spatial * gh == in_res, f"in_res {in_res} must be a power-of-two multiple of grid {gh}"
        n_time = int(round(math.log2(temporal_reduction)))
        assert 2**n_time == temporal_reduction, (
            f"temporal_reduction {temporal_reduction} must be a power of two"
        )
        self.fold_kt = temporal_kt == "fold"
        kt = 1
        if not self.fold_kt:
            kt = int(temporal_kt) if temporal_kt else (3 if temporal_reduction > 1 else 1)

        self.in_res = int(in_res)
        self.input_mode = input_mode
        assert self.input_mode in ("plucker", "origin_dir", "footprint"), self.input_mode

        self.fourier_bands = int(fourier_bands)
        self.origin_scale = float(origin_scale)
        self.footprint_depths = tuple(float(d) for d in footprint_depths)
        self.footprint_bands = int(footprint_bands)
        if self.input_mode == "footprint":
            n_fp = 3 * len(self.footprint_depths)
            self.register_buffer(
                "footprint_freqs", (2.0 ** torch.arange(self.footprint_bands)) * math.pi, persistent=False
            )
            lift_ch = 6 + n_fp + 2 * self.footprint_bands * (n_fp + 3)  # plucker + footprints + gammas
        elif self.input_mode == "origin_dir":
            self.origin_bands, self.dir_bands = int(origin_bands), int(dir_bands)
            self.register_buffer(
                "origin_freqs", (2.0 ** torch.arange(self.origin_bands)) * math.pi, persistent=False
            )
            self.register_buffer(
                "dir_freqs", (2.0 ** torch.arange(self.dir_bands)) * math.pi, persistent=False
            )
            lift_ch = 6 + 3 * 2 * self.origin_bands + 3 * 2 * self.dir_bands  # plucker + gammas
        elif self.fourier_bands > 0:
            freqs = (2.0 ** torch.arange(self.fourier_bands)) * math.pi
            self.register_buffer("fourier_freqs", freqs, persistent=False)
            lift_ch = in_ch * (1 + 2 * self.fourier_bands)
        else:
            lift_ch = in_ch

        # conv_in halves in_res up front so the full-res field never materializes at stage width.
        assert n_time <= n_spatial - 1, "spatial stem takes one downsample; need n_time <= n_spatial-1"
        n_stage = n_spatial - 1
        mults = [min(2**i, 4) for i in range(n_stage + 1)]
        dims = [base * m for m in mults]

        self.conv_in = _CausalConv3d(lift_ch, dims[0], kt=kt, ks=3, s_stride=2)
        stages = []
        for i in range(n_stage):
            blocks = nn.ModuleList()
            in_d = dims[i]
            for _ in range(num_res_blocks):
                blocks.append(_ResBlock(in_d, dims[i + 1], kt=kt))
                in_d = dims[i + 1]

            t_stride = 2 if i < n_time else 1
            kt_down = 2 if (self.fold_kt and t_stride == 2) else kt
            down = _CausalConv3d(dims[i + 1], dims[i + 1], kt=kt_down, ks=3, t_stride=t_stride, s_stride=2)
            stages.append(nn.ModuleList([blocks, down]))

        self.stages = nn.ModuleList(stages)
        self.norm_out = _RMSNorm3d(dims[-1])
        self.conv_out = _CausalConv3d(dims[-1], out_ch, kt=kt, ks=3)
        self.gradient_checkpointing = False  # per stage; the early stages hold the full-res field

    @staticmethod
    def _run_stage(stage: tuple[list[nn.Module], nn.Module], x: Tensor) -> Tensor:
        blocks, down = stage
        for blk in blocks:
            x = blk(x)

        return down(x)

    def _lift(self, x: Tensor) -> Tensor:
        """Apply the mode-dependent Fourier lift to the field ``x`` (``[plucker | extras]``, see ``forward``).

        ``lift_fp32`` computes the gammas band by band in fp32 and casts on the way out, in the same channel
        order as the fused path.
        """
        dtype = self.conv_in.conv.weight.dtype

        def _gammas(feat: Tensor, freqs: Tensor) -> list[Tensor]:
            if self.lift_fp32:
                sins, coss = [], []
                for f in freqs.float().tolist():
                    xf = feat.float() * f
                    sins.append(xf.sin().to(dtype))
                    coss.append(xf.cos().to(dtype))

                return [torch.cat(sins, dim=1), torch.cat(coss, dim=1)]

            xf = feat.unsqueeze(1) * freqs.to(feat.dtype).view(1, -1, 1, 1, 1, 1)  # (B,L,C,PT,H,W)
            return [xf.sin().flatten(1, 2), xf.cos().flatten(1, 2)]

        if self.input_mode == "origin_dir":
            parts = [x[:, :6].to(dtype)]
            parts += _gammas(x[:, 6:9], self.origin_freqs)
            parts += _gammas(x[:, 9:12], self.dir_freqs)
            return torch.cat(parts, dim=1)

        if self.input_mode == "footprint":
            parts = [x.to(dtype)]
            if self.footprint_bands > 0:
                parts += _gammas(x[:, 6:], self.footprint_freqs)  # footprint points
                parts += _gammas(x[:, 3:6], self.footprint_freqs)  # unit direction
            return torch.cat(parts, dim=1)

        if self.fourier_bands > 0:
            return torch.cat([x.to(dtype)] + _gammas(x, self.fourier_freqs), dim=1)

        return x.to(dtype)

    def _stem(self, x: Tensor) -> Tensor:
        """Lift then apply the stride-2 ``conv_in`` (fused so checkpointing recomputes the lift)."""
        return self.conv_in(self._lift(x))

    def forward(self, c2w: Tensor, K: Tensor) -> Tensor:
        """Encode cameras ``(B, PT, 4, 4)`` and normalized ``K`` ``(B, PT, 3, 3)`` to addresses.

        The rays are cast inside, in fp32 at ``in_res``. Returns ``(B, out_ch, T, gh, gw)``.
        """
        R = self.in_res
        field = compute_plucker_tokens(
            K.float(),
            c2w.float(),
            R,
            R,
            (R, R),
            device=c2w.device,
            normalize_origins=self.norm_moments,
            origin_scale=self.origin_scale,
        )
        if self.input_mode == "origin_dir":
            rays_o, rays_d = get_rays_normalized(
                K.float(),
                c2w.float(),
                R,
                R,
                c2w.device,
                normalize_origins=True,
                origin_scale=self.origin_scale,
            )  # (B, PT, R*R, 3) each
            field = torch.cat([field, rays_o, rays_d], dim=-1)
        elif self.input_mode == "footprint":
            rays_o, rays_d = get_rays_normalized(
                K.float(),
                c2w.float(),
                R,
                R,
                c2w.device,
                normalize_origins=True,
                origin_scale=self.origin_scale,
            )
            fps = [rays_o + (lam / self.origin_scale) * rays_d for lam in self.footprint_depths]
            field = torch.cat([field, *fps], dim=-1)

        # lift_fp32 keeps the field fp32 into _lift: the phase error comes from quantizing the input.
        dtype = self.conv_in.conv.weight.dtype
        x = rearrange(field if self.lift_fp32 else field.to(dtype), "b t (h w) c -> b c t h w", h=R, w=R)

        ckpt = self.gradient_checkpointing and self.training
        x = checkpoint(self._stem, x, use_reentrant=False) if ckpt else self._stem(x)

        for stage in self.stages:
            x = (
                checkpoint(self._run_stage, stage, x, use_reentrant=False)
                if ckpt
                else self._run_stage(stage, x)
            )

        return self.conv_out(F.silu(self.norm_out(x)))
