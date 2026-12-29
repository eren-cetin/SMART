"""Explicit pose-grid routing: the write destination as a fixed function of the camera.

Each (layer, head) hashes a quantized (x, z, yaw) cell of the frame-0-rebased camera to a slot, so slot
``m`` names a known set of map cells and nothing is learned; heads run staggered offsets and optionally two
resolutions, so a pose near one head's cell edge sits mid-cell in another. Camera convention as in
``src/data/camera_geometry.agent_pose_to_c2w``: world ``(x, up, z)``, forward ``(cos t, 0, -sin t)``,
positions in maze-cell units.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

# Odd 32-bit primes for the Instant-NGP style xor hash; int64 arithmetic, non-negative remainder.
_P = (2654435761, 805459861, 3674653429, 2097192037, 1434869437)


def grid_unit_params(
    layer_idx: int,
    num_heads: int,
    cell_size: float = 1.0,
    yaw_bins: int = 4,
    multires: bool = True,
    device=None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the per-head grid geometry of one layer: ``(size, ox, oz, oyaw)``, each ``(H,)``.

    Unit ``u = layer * H + h`` gets cell edge ``size`` (doubled on odd units under ``multires``),
    a position offset staggered in quarter cells over a 4 x 4 pattern of units, and a heading
    offset staggered over the yaw bins.
    """
    u = layer_idx * num_heads + torch.arange(num_heads, device=device)
    size = torch.full((num_heads,), float(cell_size), device=device)
    if multires:
        size = size * (1 + (u % 2)).float()
    ox = (u % 4).float() / 4 * size
    oz = ((u // 4) % 4).float() / 4 * size
    yb = max(int(yaw_bins), 1)
    oyaw = (u % yb).float() / yb * (2 * math.pi / yb)
    return size, ox, oz, oyaw


def grid_raw_cells(
    c2w_lat: Tensor,
    layer_idx: int,
    num_heads: int,
    cell_size: float = 1.0,
    yaw_bins: int = 4,
    multires: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the unhashed cell of every frame per head: ``(cx, cz, cy)`` int64, each ``(B, T, H)``."""
    c = c2w_lat.float()
    x, z = c[..., 0, 3], c[..., 2, 3]  # (B, T) ground plane
    yaw = torch.atan2(-c[..., 2, 2], c[..., 0, 2])  # forward = (cos t, 0, -sin t)
    size, ox, oz, oyaw = grid_unit_params(layer_idx, num_heads, cell_size, yaw_bins, multires, c2w_lat.device)
    cx = torch.floor((x[..., None] + ox) / size).long()  # (B, T, H)
    cz = torch.floor((z[..., None] + oz) / size).long()
    if yaw_bins > 1:
        two_pi = 2 * math.pi
        cy = torch.floor(torch.remainder(yaw[..., None] + oyaw, two_pi) / (two_pi / yaw_bins)).long()
    else:
        cy = torch.zeros_like(cx)
    return cx, cz, cy


def grid_route_cells(
    c2w_lat: Tensor,
    tpf: int,
    layer_idx: int,
    num_heads: int,
    num_slots: int,
    cell_size: float = 1.0,
    yaw_bins: int = 4,
    multires: bool = True,
    token_hash: bool = False,
    hash_mode: str = "xor",
) -> Tensor:
    """Return the slot index per write token and head from the latent-frame cameras.

    Args:
        c2w_lat: ``(B, T, 4, 4)`` frame-0-rebased cameras of the write frames.
        tpf: Write tokens per frame; token ``s`` belongs to frame ``s // tpf``.
        layer_idx: Layer index; offsets and resolutions are keyed on ``(layer, head)``.
        num_heads: ``H``.
        num_slots: ``M``.
        cell_size: Base cell edge in world (maze-cell) units.
        yaw_bins: Heading bins over the full turn; 1 disables heading.
        multires: Odd units use ``2 * cell_size`` (coarse) and even units ``cell_size``.
        token_hash: Also hash the within-frame token index, so a frame's ``tpf`` region tokens
            spread over slots instead of sharing one.
        hash_mode: ``"xor"`` scatters cells pseudo-randomly over the slots (fine grids, many
            cells per slot). ``"tile"`` is the bijection for coarse grids: slot =
            ``((cx mod nx) * nz + cz mod nz) * yaw_bins + cy`` with ``nx * nz * yaw_bins == M``,
            so one slot is one contiguous region (per heading bin) repeating every ``nx`` cells.

    Returns:
        ``(B, T * tpf, H)`` int64 slot indices in ``[0, M)``.
    """
    B, T = c2w_lat.shape[:2]
    dev = c2w_lat.device
    cx, cz, cy = grid_raw_cells(c2w_lat, layer_idx, num_heads, cell_size, yaw_bins, multires)
    if hash_mode == "tile":
        yb = max(int(yaw_bins), 1)
        n_sp = num_slots // yb
        nx = int(math.isqrt(n_sp))
        nz = n_sp // nx
        assert nx * nz * yb == num_slots and not token_hash, (
            f"tile needs num_slots = nx * nz * yaw_bins and no token_hash (got M={num_slots}, yaw_bins={yb})"
        )
        h = (torch.remainder(cx, nx) * nz + torch.remainder(cz, nz)) * yb + cy
        return h.unsqueeze(2).expand(B, T, tpf, num_heads).reshape(B, T * tpf, num_heads)
    assert hash_mode == "xor", hash_mode
    u = layer_idx * num_heads + torch.arange(num_heads, device=dev)  # (H,) unit id
    h = (cx * _P[0]) ^ (cz * _P[1]) ^ (cy * _P[2]) ^ (u.view(1, 1, -1) * _P[3])
    h = h.unsqueeze(2).expand(B, T, tpf, num_heads)  # (B, T, tpf, H)
    if token_hash:
        tok = torch.arange(tpf, device=dev).view(1, 1, -1, 1)
        h = h ^ (tok * _P[4])
    return torch.remainder(h, num_slots).reshape(B, T * tpf, num_heads)


def footprint_route_cells(
    o_metric: Tensor,
    dirs: Tensor,
    layer_idx: int,
    num_heads: int,
    num_slots: int,
    cell_size: float = 2.0,
    depths: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0),
) -> Tensor:
    """Return the slot index per tile token and head from the tile's footprint point.

    All lengths are in world units (Minecraft blocks). Unit ``u = layer * H + h`` uses depth
    ``depths[u % len(depths)]`` along the tile's mean ray and a quarter-cell offset staggered over units;
    the footprint point ``o + depth * d`` is quantized to a 3D voxel of edge ``cell_size`` and xor-hashed
    with the unit id to ``[0, M)``. The same place seen again from another camera lands in the same slot
    (up to the voxel edge).

    Args:
        o_metric: ``(B, T, 3)`` camera centers.
        dirs: ``(B, T, K, 3)`` unit mean rays of the ``K`` tiles.
        layer_idx: Layer index; depth and offset are keyed on ``(layer, head)``.
        num_heads: ``H``.
        num_slots: ``M``.
        cell_size: Voxel edge.
        depths: Depth ladder cycled over units.

    Returns:
        ``(B, T * K, H)`` int64 slot indices in ``[0, M)``.
    """
    B, T, K = dirs.shape[:3]
    dev = dirs.device
    u = layer_idx * num_heads + torch.arange(num_heads, device=dev)  # (H,)
    lam = torch.tensor(depths, device=dev, dtype=torch.float32)[u % len(depths)]  # (H,)
    off = (
        torch.stack([(u % 4).float(), ((u // 4) % 4).float(), ((u // 16) % 4).float()], dim=-1)
        / 4
        * cell_size
    )
    p = o_metric[:, :, None, None, :] + lam.view(1, 1, 1, -1, 1) * dirs[:, :, :, None, :]  # (B, T, K, H, 3)
    c = torch.floor((p + off.view(1, 1, 1, -1, 3)) / cell_size).long()
    h = (c[..., 0] * _P[0]) ^ (c[..., 1] * _P[1]) ^ (c[..., 2] * _P[2]) ^ (u.view(1, 1, 1, -1) * _P[3])
    return torch.remainder(h, num_slots).reshape(B, T * K, num_heads)
