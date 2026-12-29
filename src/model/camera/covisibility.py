"""Frustum co-visibility between posed frames."""

from __future__ import annotations

import math

import torch


def frustum_cover(
    c2w: torch.Tensor,
    K: torch.Tensor,
    probe_depths: tuple[float, ...] = (0.5, 1.0, 2.0),
    depth_cap: float = 3.0,
    fov_pad: float = 1.0,
    level_pitch_deg: float = 0.0,
) -> torch.Tensor:
    """Return whether frame ``s`` observes content in front of frame ``tp``.

    For each target ``tp`` a set of probe points ``pos_tp + d * fwd_tp`` (one per ``probe_depths``) is
    placed along its optical axis; ``s`` covers ``tp`` if any probe falls inside the view frustum of
    ``s`` and within ``depth_cap`` of ``s`` (a far in-frustum hit is usually occluded in a maze).
    ``c2w`` columns are ``(right, down, forward)``; ``K`` is the normalized intrinsic, so the half-FoV
    tangent is ``0.5 / K[0, 0]``.

    Args:
        c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world.
        K: ``(B, T, 3, 3)`` normalized intrinsics.
        probe_depths: Optical-axis depths (world units) at which to test co-visibility.
        depth_cap: Maximum distance from the observing camera for a hit to count.
        fov_pad: Multiplier on the half-FoV tangent (>1 widens the cone).
        level_pitch_deg: Camera mount pitch to invert when probing forward.

    Returns:
        ``(B, T, T)`` bool, indexed ``[target, source]``.
    """
    pos = c2w[:, :, :3, 3]  # (B, T, 3)
    right, down, fwd = c2w[:, :, :3, 0], c2w[:, :, :3, 1], c2w[:, :, :3, 2]

    # Inverse of the mount pitch (fwd' = cp*fwd + sp*down); valid after the rebase since all axes co-rotate.
    probe_fwd = fwd
    if level_pitch_deg:
        cp, sp = math.cos(math.radians(level_pitch_deg)), math.sin(math.radians(level_pitch_deg))
        probe_fwd = cp * fwd - sp * down

    tan_x = (0.5 / K[:, :, 0, 0]) * fov_pad  # (B, T)
    tan_y = (0.5 / K[:, :, 1, 1]) * fov_pad
    B, T = pos.shape[:2]
    cover = torch.zeros(B, T, T, dtype=torch.bool, device=c2w.device)

    for d in probe_depths:
        p = pos + d * probe_fwd  # (B, Tp, 3): probe in front of each target, de-pitched if asked
        w = p[:, :, None, :] - pos[:, None, :, :]  # (B, Tp, Ts, 3): source -> probe
        z = (w * fwd[:, None, :, :]).sum(-1)  # depth along source optical axis
        x = (w * right[:, None, :, :]).sum(-1)
        y = (w * down[:, None, :, :]).sum(-1)

        cover |= (
            (z > 1e-4)
            & (z < depth_cap)
            & (x.abs() < tan_x[:, None, :] * z)
            & (y.abs() < tan_y[:, None, :] * z)
        )

    return cover
