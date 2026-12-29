"""PSNR from a mean squared error, the one formula every trainer, task and metric reducer shares.

Two conventions coexist and both go through `psnr_from_mse`: the pooled number (one log of the
mean MSE, the DFoT / torchmetrics convention) and the mean of per-frame dB values (never smaller, by
Jensen's inequality). Which one a caller reports is its own choice; see ``MetricSuite``.
"""

from __future__ import annotations

import math


def psnr_from_mse(mse: float, max_val: float = 2.0) -> float:
    """Return the PSNR in dB of an MSE, defaulting to the latent peak of 2.

    Wan-VAE latents live in roughly ``[-1, 1]``, so the latent PSNR uses ``peak^2 = 4``; it is only
    useful for trend comparisons.

    Warning:
        Pass ``max_val=1.0`` for 0-1 RGB. The default in pixel space inflates every number by
        ``20 * log10(2) = 6.02`` dB.
    """
    return 10.0 * math.log10((max_val**2) / max(mse, 1e-12))
