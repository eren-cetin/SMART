"""Pixel-rate vs latent-rate frame bookkeeping.

The Wan VAE folds 4 pixel frames into one latent frame (``T_pix = 4 * T_lat - 3``); pixel-space runs and
the stride-1 MilliVid latents have one frame per frame. Cameras and actions travel at the pixel rate, the
models see the latent rate, and these three helpers are the only place the fold rule is spelled out.
"""

import numpy as np


def infer_fold(n_pix: int, n_lat: int) -> int:
    """Return the pixel frames per latent frame implied by the two lengths (1 when they agree)."""
    return (n_pix - 1) // (n_lat - 1) if n_lat > 1 else 1


def address_fold(model) -> int:
    """Return the fold a memory's address grid expects: 1 in pixel space or without the temporal fold, else 4."""
    return 1 if (model.latent_ch == 3 or not getattr(model, "plucker_encoder_temporal_fold", True)) else 4


def pix_to_lat(T_pix: int, T_lat: int) -> np.ndarray:
    """Map each pixel frame to its causal latent frame under Wan-VAE expansion.

    Wan-VAE expands ``T_lat`` latent frames to ``T_pix = 4*T_lat - 3`` pixel
    frames: latent 0 owns pixel 0, latent ``k>=1`` owns pixels ``[4k-3, 4k+1)``.
    The inverse is ``t_lat = (t_pix + 3) // 4`` (clamped). With no temporal
    expansion (``T_pix == T_lat``) the map is the identity.
    """
    if T_pix == T_lat:  # no temporal expansion
        return np.arange(T_pix)
    return ((np.arange(T_pix) + 3) // 4).clip(0, T_lat - 1)
