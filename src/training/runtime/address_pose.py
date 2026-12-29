"""Auxiliary objective for the SlotMemory geometry-address path.

The write addresses (``PluckerEncoder -> addr_pooler -> addr_proj``) are both the write keys and the
router input, so their geometry decides how many memory slots the router can reach. These loss terms
keep them pose-informative and well spread:

  * pose reconstruction: keeps the camera pose recoverable (used together with the terms below);
  * variance + covariance (VICReg): spreads the address cloud over many dimensions;
  * K-token decorrelation: keeps a frame's pooled region tokens distinct;
  * smoothness: keeps the addresses of pose-matched frames close.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from src.model.memory.slot.address_embedding import tile_ray_code

__all__ = [
    "pose_targets",
    "pose_errors",
    "tile_ray_targets",
    "tile_ray_errors",
    "forward_from_pose",
    "var_cov_losses",
    "tokdec_loss",
    "pose_smooth_loss",
]


def pose_targets(c2w_pix: Tensor, t_lat: int, origin_scale: float, n_poses: int) -> Tensor:
    """Return the fold-group pose targets ``(B, T, n_poses, 9)`` of pixel-rate frame-0-rebased cameras.

    Latent frame ``i`` owns pixel frames ``[n*i - (n-1) .. n*i]`` (the causal Wan fold, ``n`` = the
    temporal reduction); frame 0 owns pixel frame 0 alone and its slots are replicated. Each pose
    is ``[t / origin_scale, R[:,0], R[:,1]]``.

    Args:
        c2w_pix: ``(B, PT, 4, 4)`` fp32 camera-to-world, already frame-0-rebased.
        t_lat: Number of content (latent) frames ``T``.
        origin_scale: Divisor bringing translations into ~``[-1, 1]``.
        n_poses: Poses per latent frame (the fold factor).
    """
    dev = c2w_pix.device
    i = torch.arange(t_lat, device=dev)
    off = torch.arange(n_poses - 1, -1, -1, device=dev)  # [n-1 .. 0]
    idx = (n_poses * i[:, None] - off[None, :]).clamp(0, c2w_pix.shape[1] - 1)  # (T, n_poses)
    c = c2w_pix[:, idx]  # (B, T, n_poses, 4, 4)
    return torch.cat([c[..., :3, 3] / origin_scale, c[..., :3, 0], c[..., :3, 1]], dim=-1)


def forward_from_pose(p9: Tensor) -> Tensor:
    """Return the unit forward axis (third rotation column) of ``(..., 9)`` poses by Gram-Schmidt."""
    b1 = F.normalize(p9[..., 3:6], dim=-1)
    a2 = p9[..., 6:9]
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.cross(b1, b2, dim=-1)


def pose_errors(pred9: Tensor, tgt9: Tensor, origin_scale: float) -> tuple[Tensor, Tensor]:
    """Return the errors of ``(..., 9)`` poses: position (world units) and forward angle (deg)."""
    pos_err = (pred9[..., :3] - tgt9[..., :3]).norm(dim=-1) * origin_scale
    cosang = (forward_from_pose(pred9) * forward_from_pose(tgt9)).sum(-1).clamp(-1.0, 1.0)
    return pos_err, torch.rad2deg(torch.acos(cosang))


def tile_ray_targets(
    c2w_pix: Tensor,
    K_pix: Tensor,
    t_lat: int,
    n_poses: int,
    grid_hw: tuple[int, int],
    tiles: tuple[int, int],
    scale: float,
    depths: tuple[float, float] = (4.0, 16.0),
) -> Tensor:
    """Return the fold-group per-tile ray targets ``(B, T, K, n_poses, 9)`` of tiled pooled tokens.

    Tile ``k = r * cols + c`` of the ``(gh, gw)`` patch grid (the ``tile_patch_perm`` order). Each
    target is ``[mean unit ray direction of the tile (3), (o + depths[0] d) / scale (3),
    (o + depths[1] d) / scale (3)]`` per fold camera (same owner rule as :func:`pose_targets`): where
    the tile looks, in world units, so region tokens that see the same place from different cameras
    get close targets, unlike a camera pose shared by every token of the frame.
    """
    dev = c2w_pix.device
    i = torch.arange(t_lat, device=dev)
    off = torch.arange(n_poses - 1, -1, -1, device=dev)  # [n-1 .. 0]
    idx = (n_poses * i[:, None] - off[None, :]).clamp(0, c2w_pix.shape[1] - 1).reshape(-1)  # (T*n,)
    code = tile_ray_code(c2w_pix[:, idx], K_pix[:, idx], grid_hw, tiles, depths)  # (B, T*n, K, 9) metric
    tgt = torch.cat([code[..., :3], code[..., 3:] / scale], dim=-1)
    return rearrange(tgt, "b (t n) k c -> b t k n c", n=n_poses)


def tile_ray_errors(pred9: Tensor, tgt9: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    """Return the tile-ray errors: near-footprint distance (world units) and direction angle (deg)."""
    gaze_err = (pred9[..., 3:6] - tgt9[..., 3:6]).norm(dim=-1) * scale
    cosang = (F.normalize(pred9[..., :3], dim=-1) * tgt9[..., :3]).sum(-1).clamp(-1.0, 1.0)
    return gaze_err, torch.rad2deg(torch.acos(cosang))


def var_cov_losses(addr: Tensor) -> tuple[Tensor, Tensor]:
    """Return the VICReg variance hinge and off-diagonal covariance of ``(B, T, K, H, d)`` addresses.

    Both are per head. Variance alone is satisfiable inside a low-rank subspace (just rescale), so the
    covariance term is what raises the effective rank; both are needed.
    """
    z = rearrange(addr.float(), "b t k h d -> h (b t k) d")
    z = z - z.mean(dim=1, keepdim=True)
    loss_var = F.relu(1.0 - (z.var(dim=1) + 1e-4).sqrt()).mean()
    n, d = z.shape[1], z.shape[2]
    cov = torch.einsum("hnd,hne->hde", z, z) / max(n - 1, 1)
    off = cov.pow(2).sum() - cov.diagonal(dim1=-2, dim2=-1).pow(2).sum()
    return loss_var, off / (z.shape[0] * d)


def tokdec_loss(addr: Tensor) -> Tensor:
    """Return the mean squared off-diagonal cosine among a frame's ``K`` pooled address tokens.

    Nothing else separates them when every token of a frame regresses the same pose, so without
    this they collapse to one token and the frame writes ``K`` copies of a single address.
    """
    tok = F.normalize(rearrange(addr.float(), "b t k h d -> b t k (h d)"), dim=-1)
    g = torch.einsum("btkd,btld->btkl", tok, tok)
    k = g.shape[-1]
    if k < 2:
        return g.new_zeros(())

    off = ~torch.eye(k, dtype=torch.bool, device=g.device)
    return g.pow(2)[..., off].mean()


def pose_smooth_loss(addr: Tensor, c2w_lat: Tensor, pos_eps: float = 0.4, head_cos: float = 0.9) -> Tensor:
    """Pull the addresses of pose-matched frames together: ``mean(1 - cos)`` over matched pairs.

    The counterweight to :func:`var_cov_losses`: keeps the addresses of near-duplicate poses matched
    while the cloud spreads. The gates mirror ``train.revisit_pos_eps`` / ``revisit_head_cos``, so the
    pairs it protects are the pairs the revisit targets query.

    Args:
        addr: ``(B, T, K, H, d)`` addresses.
        c2w_lat: ``(B, T, 4, 4)`` latent-rate frame-0-rebased cameras.
        pos_eps: Maximum position distance (world units) of a matched pair.
        head_cos: Minimum cosine between the forward axes of a matched pair.
    """
    a = F.normalize(addr.float(), dim=-1)
    cos = torch.einsum("btkhd,bskhd->bts", a, a) / (a.shape[2] * a.shape[3])  # (B, T, T)

    with torch.no_grad():
        pos = c2w_lat[..., :3, 3].float()
        fwd = F.normalize(c2w_lat[..., :3, 2].float(), dim=-1)
        hcos = torch.einsum("btd,bsd->bts", fwd, fwd).clamp(-1.0, 1.0)
        eye = torch.eye(pos.shape[1], dtype=torch.bool, device=pos.device)
        match = (torch.cdist(pos, pos) < pos_eps) & (hcos > head_cos) & ~eye

    return (1.0 - cos)[match].mean() if bool(match.any()) else cos.new_zeros(())
