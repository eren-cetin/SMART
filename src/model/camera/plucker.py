"""Ray utilities for Plucker coordinates.

Adapted from https://github.com/nv-tlabs/lyra/blob/main/src/models/utils/data.py
"""

import torch
from einops import rearrange, repeat
from packaging import version as pver


def custom_meshgrid(*args):
    """Return an ``ij``-indexed meshgrid across torch versions."""
    if pver.parse(torch.__version__) < pver.parse("1.10"):
        return torch.meshgrid(*args)
    else:
        return torch.meshgrid(*args, indexing="ij")


def get_rays_normalized(intrinsics, c2w, h, w, device, normalize_origins=False, origin_scale=1.0):
    """Return ray origins and unit directions on an ``h x w`` grid from normalized intrinsics.

    ``intrinsics`` is (B, V, 3, 3) holding ``fx/W, fy/H, cx/W, cy/H``. With ``normalize_origins``,
    ray origins are divided by ``origin_scale`` so they land in a bounded range.
    """
    B, V = c2w.shape[:2]
    dtype = intrinsics.dtype

    # Normalized UV grid: patch centres in [0, 1], shape (B, V, N).
    j, i = custom_meshgrid(
        torch.linspace(0.5 / h, 1 - 0.5 / h, h, device=device, dtype=dtype),
        torch.linspace(0.5 / w, 1 - 0.5 / w, w, device=device, dtype=dtype),
    )
    i = repeat(rearrange(i, "h w -> 1 1 (h w)"), "1 1 n -> b v n", b=B, v=V)  # (B, V, N)
    j = repeat(rearrange(j, "h w -> 1 1 (h w)"), "1 1 n -> b v n", b=B, v=V)

    fx = intrinsics[..., 0, 0:1]  # (B, V, 1)
    fy = intrinsics[..., 1, 1:2]
    cx = intrinsics[..., 0, 2:3]
    cy = intrinsics[..., 1, 2:3]

    xs = (i - cx) / fx  # (B, V, N)
    ys = (j - cy) / fy
    zs = torch.ones_like(xs)

    directions = rearrange([xs, ys, zs], "c b v n -> b v n c")  # (B, V, N, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    rays_d = directions @ c2w[..., :3, :3].transpose(-1, -2)
    rays_o = repeat(c2w[..., :3, 3], "b v c -> b v n c", n=h * w)
    if normalize_origins:
        rays_o = rays_o / origin_scale

    return rays_o, rays_d


def compute_plucker_tokens(
    intrinsics: torch.Tensor,
    c2w: torch.Tensor,
    H: int,
    W: int,
    latent_res: tuple[int, int],
    device: torch.device,
    normalize_origins: bool = False,
    origin_scale: float = 1.0,
) -> torch.Tensor:
    """Compute per-token Plucker ray embeddings at latent resolution.

    Follows the Lyra approach, but works on normalized intrinsics directly so each token's ray
    passes through the centre of its patch.

    Args:
        intrinsics: (B, V, 3, 3) normalized camera intrinsics.
        c2w: (B, V, 4, 4) camera-to-world extrinsics.
        H: Full image height (unused; the intrinsics are already normalized).
        W: Full image width (unused).
        latent_res: (latent_h, latent_w) spatial size of the token grid.
        device: Target device.
        normalize_origins: Divide ray origins by ``origin_scale`` before the cross product, so the
            moments ``m = (o / S) x d`` stay bounded. False keeps metric moments.
        origin_scale: Origin divisor used when ``normalize_origins`` is set.

    Returns:
        Plucker coordinates ``(o x d, d)`` of shape (B, V, N, 6), N = latent_h * latent_w.
    """
    lH, lW = latent_res
    rays_o, rays_d = get_rays_normalized(intrinsics, c2w, lH, lW, device, normalize_origins, origin_scale)

    rays_dxo = torch.cross(rays_o, rays_d, dim=-1)  # (B, V, N, 3)
    plucker = torch.cat([rays_dxo, rays_d], dim=-1)  # (B, V, N, 6)
    return plucker
