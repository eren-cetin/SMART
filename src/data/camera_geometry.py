"""Shared camera geometry: agent pose <-> c2w / normalized K / RE10K rows.

Pure functions (no dataset or IO dependencies) used by every camera-posed loader, the offline VAE encoder
and the evaluation tasks, so camera-to-world matrices and intrinsics are identical across consumers.
"""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = [
    "build_intrinsics",
    "agent_pose_to_c2w",
    "c2w_K_to_cameras_row",
    "c2w_K_to_dfot_cond",
    "MEMORY_MAZE_CAMERA_PITCH_DEG",
    "_ENCODED_EYE_HEIGHT",
    "_ENCODED_FOV_VERTICAL_DEG",
]

# Memory Maze's camera mount tilt in the MuJoCo model: atan(0.1) = 5.71 deg down.
MEMORY_MAZE_CAMERA_PITCH_DEG = 5.71

# Eye height used by the offline encoder. The value only has to be consistent: a constant camera
# height cancels under the frame-0 rebasing in agent_pose_to_c2w. It corresponds to the MuJoCo
# model's head_body 0.6 + camera pos[2] 0.3 = 0.9 world units, divided by xy_scale 2.0.
_ENCODED_EYE_HEIGHT = 0.45

# Maze cameras are FoV-only, so K is rebuilt rather than read back from the shards.
_ENCODED_FOV_VERTICAL_DEG = 80.0


def build_intrinsics(
    num_frames: int,
    height: int,
    width: int,
    fov_vertical_deg: float,
    fov_horizontal_deg: float | None = None,
) -> torch.Tensor:
    """Build ``(T, 3, 3)`` normalized intrinsics shared across frames from the field of view.

    The entries are ``fx/W, fy/H, cx/W, cy/H``, the convention ``compute_plucker_tokens`` consumes.
    ``get_rays_normalized`` builds its UV grid in [0, 1], so pixel-space intrinsics would collapse
    every ray to nearly the same direction.

    Args:
        num_frames: Number of frames ``T``.
        height: Image height in pixels.
        width: Image width in pixels.
        fov_vertical_deg: Vertical field of view. For square pixels ``fx/W = fy/H = 0.5 / tan(fov/2)``.
        fov_horizontal_deg: Horizontal field of view for anisotropic frames (a 16:9 render squeezed to
            a square); None keeps square pixels.

    Returns:
        The intrinsics, float32.
    """
    fov_rad = math.radians(fov_vertical_deg)
    fy_pixel = (height / 2.0) / math.tan(fov_rad / 2.0)
    if fov_horizontal_deg is None:
        fx_pixel = fy_pixel  # square pixels: vertical FoV determines both
    else:
        fx_pixel = (width / 2.0) / math.tan(math.radians(fov_horizontal_deg) / 2.0)
    K = torch.tensor(
        [
            [fx_pixel / width, 0.0, 0.5],
            [0.0, fy_pixel / height, 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return K.unsqueeze(0).expand(num_frames, 3, 3).contiguous()


def agent_pose_to_c2w(
    agent_pos: np.ndarray,
    agent_dir: np.ndarray,
    eye_height: float,
    height: np.ndarray | None = None,
    pitch_deg: float = 0.0,
) -> torch.Tensor:
    """Build frame-0-rebased ``(T, 4, 4)`` c2w from a planar agent track (Memory Maze / Minecraft).

    The maze world has ``+Z`` up and ``+theta`` (CCW from above) is a left turn. The cameras live in a
    y-up world, ``(x_maze, y_maze) -> (x, eye_height, -y_maze)``: the sign flip on the maze's y axis keeps
    the handedness, so a left turn stays a left turn. The camera basis satisfies ``right x down = forward``
    (image y down):

      right   = forward x up                  (col 0 of c2w)
      down    = forward x right               (col 1; -up for a level camera)
      forward = (cos theta, 0, -sin theta)    (col 2; the agent heading)

    Every frame is then premultiplied by ``inv(c2w[0])``, so ``c2w[0] = I`` and later frames are relative
    to the window's first pose.

    Args:
        agent_pos: ``(T, 2)`` floor position, or ``(T, 3)`` with a per-frame height delta in column 2
            (Minecraft's video-estimated bobbing).
        agent_dir: ``(T, 2)`` unit heading ``(cos theta, sin theta)``.
        eye_height: Constant camera height; the height delta is added to it.
        height: ``(T,)`` height delta; overrides ``agent_pos[:, 2]``.
        pitch_deg: Constant downward mount tilt. Memory Maze callers must pass
            ``MEMORY_MAZE_CAMERA_PITCH_DEG``, or their poses disagree with their RGB and depth.

    Returns:
        The camera-to-world matrices, float32.
    """
    T = agent_pos.shape[0]
    agent_pos = np.asarray(agent_pos)
    if height is None and agent_pos.shape[1] >= 3:
        height = agent_pos[:, 2]

    eye = torch.zeros(T, 3, dtype=torch.float32)
    eye[:, 0] = torch.from_numpy(np.asarray(agent_pos[:, 0])).float()
    eye[:, 1] = float(eye_height)
    if height is not None:
        eye[:, 1] += torch.from_numpy(np.asarray(height)).float()
    eye[:, 2] = -torch.from_numpy(np.asarray(agent_pos[:, 1])).float()

    forward = torch.zeros(T, 3, dtype=torch.float32)
    forward[:, 0] = torch.from_numpy(np.asarray(agent_dir[:, 0])).float()
    forward[:, 2] = -torch.from_numpy(np.asarray(agent_dir[:, 1])).float()
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    up = torch.tensor([0.0, 1.0, 0.0]).expand(T, 3)
    right = torch.cross(forward, up, dim=-1)
    right = right / right.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    down = torch.cross(forward, right, dim=-1)

    if pitch_deg:
        # Tilt the optical axis down about the camera's own right axis, as the maze depth raycaster does.
        cp = math.cos(math.radians(float(pitch_deg)))
        sp = math.sin(math.radians(float(pitch_deg)))
        forward, down = cp * forward + sp * down, -sp * forward + cp * down

    R_c2w = torch.stack([right, down, forward], dim=-1)
    c2w = torch.zeros(T, 4, 4, dtype=torch.float32)
    c2w[:, :3, :3] = R_c2w
    c2w[:, :3, 3] = eye
    c2w[:, 3, 3] = 1.0

    c2w_inv_0 = torch.linalg.inv(c2w[0:1])
    c2w = c2w_inv_0 @ c2w
    return c2w


def rebase_c2w(c2w: torch.Tensor) -> torch.Tensor:
    """Re-express batched ``(B, T, 4, 4)`` camera-to-world poses relative to frame 0.

    Frame 0 becomes the identity; idempotent on already-rebased poses. Keep ``c2w`` in fp32; a bf16
    inverse is inaccurate.
    """
    return torch.linalg.inv(c2w[:, 0:1]) @ c2w


def c2w_K_to_cameras_row(c2w: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Pack ``(N, 4, 4)`` c2w and ``(N, 3, 3)`` normalized K into ``(N, 18)`` RE10K camera rows.

    The layout, as stored in the encoded shards' ``cameras.npy``:

        [0:4]   = fx_norm, fy_norm, cx_norm, cy_norm
        [4:6]   = padding zeros
        [6:18]  = 3x4 w2c (row-major)
    """
    n = c2w.shape[0]
    w2c = torch.linalg.inv(c2w)
    cameras = torch.zeros(n, 18, dtype=torch.float32)
    cameras[:, 0] = K[:, 0, 0]
    cameras[:, 1] = K[:, 1, 1]
    cameras[:, 2] = K[:, 0, 2]
    cameras[:, 3] = K[:, 1, 2]
    cameras[:, 6:18] = w2c[:, :3, :].reshape(n, 12)
    return cameras


def c2w_K_to_dfot_cond(c2w: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Pack ``(N, 4, 4)`` c2w and ``(N, 3, 3)`` normalized K into the ``(N, 16)`` DFoT pose vector.

    The layout DFoT's ``CameraPose.from_vectors`` consumes (``src/external/dfot/utils/geometry_utils.py``):
    normalized ``[fx, fy, cx, cy]`` followed by the row-major 3x4 world-to-camera, i.e. the RE10K row of
    :func:`c2w_K_to_cameras_row` without its two padding zeros.
    """
    rows = c2w_K_to_cameras_row(c2w, K)
    return torch.cat([rows[:, :4], rows[:, 6:]], dim=-1)
