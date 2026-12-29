"""The Wan flow-matching time shift, shared by the timestep samplers and every sampler's Euler grid."""

from __future__ import annotations

import torch


def apply_wan_shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply the Wan flow-matching shift ``s * t / (1 + (s - 1) * t)`` to timesteps in ``[0, 1]``.

    Endpoints are preserved (0 -> 0, 1 -> 1). For shift > 1 the density is
    concentrated at higher noise levels. Wan's recommended values:
      - Wan2.1-1.3B 480p: shift = 5
      - Wan2.1-14B  480p: shift = 3
      - Wan2.1-14B  720p: shift = 5
    """
    if shift == 1.0:
        return t

    return shift * t / (1.0 + (shift - 1.0) * t)
