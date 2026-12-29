"""Lifted camera projections for projective attention."""

import torch


def build_lifted_projection(K: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
    """Build the lifted 4x4 homogeneous projection matrix from intrinsics and c2w.

    ``P_c = [[K_c R_c, K_c t_c], [0, 1]]``, where ``R_c, t_c`` are the world-to-camera rotation and
    translation.

    Args:
        K: (B, T, 3, 3) intrinsic matrices.
        c2w: (B, T, 4, 4) camera-to-world extrinsic matrices.

    Returns:
        (B, T, 4, 4) lifted projection matrices.
    """
    # World-to-camera: R = c2w[:3,:3]^T, t = -R @ c2w[:3,3].
    R_w2c = c2w[..., :3, :3].transpose(-1, -2)  # (B, T, 3, 3)
    t_w2c = -R_w2c @ c2w[..., :3, 3:]  # (B, T, 3, 1)

    P = torch.zeros_like(c2w)
    P[..., :3, :3] = K @ R_w2c
    P[..., :3, 3:] = K @ t_w2c
    P[..., 3, 3] = 1.0
    return P
