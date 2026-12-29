"""Noise schedules and the prediction targets they imply.

  * ``rectified_flow`` (Wan-based models): ``alpha = 1 - t``, ``sigma = t``, target ``v = eps - x0``.
  * ``cosine_vp`` (MilliVid): the shifted-cosine variance-preserving schedule of Simple Diffusion with
    the v-prediction target ``v = alpha * eps - sigma * x0``, as in ``src/external/millivid``.

Both use ``t = 0`` clean and ``t = 1`` noise, so the samplers in :mod:`src.diffusion.timesteps` apply to
either. Use ``sampling_method: uniform`` with ``cosine_vp``; the cosine schedule already shapes the SNR.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import Tensor


class NoiseSchedule(ABC):
    """A ``t -> (alpha, sigma)`` map plus the prediction target it implies.

    Stateless and parameter-free: construct one per process and share it. ``t`` may carry any shape
    that broadcasts against the leading dims of the data (the trainers pass ``(B, frame)`` against
    ``(B, frame, C, H, W)``); the trailing singleton dims are added here so callers never have to.

    Attributes:
        name: Config name that selects this schedule.
    """

    name: ClassVar[str]

    @abstractmethod
    def coefficients(self, t: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(alpha, sigma)`` at ``t``, shaped exactly like ``t``."""

    @abstractmethod
    def _target(self, x0: Tensor, eps: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        """Return the regression target given pre-broadcast coefficients."""

    @abstractmethod
    def _to_x0(self, x_t: Tensor, pred: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        """Invert the target back to ``x0`` given pre-broadcast coefficients."""

    def broadcast(self, t: Tensor, ndim: int) -> tuple[Tensor, Tensor]:
        """Return ``(alpha, sigma)`` with trailing singleton dims so they broadcast to ``ndim``.

        Args:
            t: Noise levels, ``(B, ...)``, with fewer dims than the data.
            ndim: Rank of the data tensor the coefficients must multiply.

        Returns:
            ``(alpha, sigma)``, each ``t.shape`` followed by ``ndim - t.ndim`` singleton axes.
        """
        alpha, sigma = self.coefficients(t)
        shape = (*t.shape, *([1] * (ndim - t.ndim)))
        return alpha.reshape(shape), sigma.reshape(shape)

    def add_noise(self, x0: Tensor, eps: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """Noise ``x0`` to level ``t`` and return the matching regression target.

        Args:
            x0: Clean data, ``(B, frame, ...)``.
            eps: Standard normal noise shaped like ``x0``.
            t: Noise levels, ``(B, frame)`` or anything that broadcasts against ``x0``'s
                leading dims.

        Returns:
            ``(x_t, target)``, both shaped like ``x0``.
        """
        alpha, sigma = self.broadcast(t, x0.ndim)
        return alpha * x0 + sigma * eps, self._target(x0, eps, alpha, sigma)

    def to_x0(self, x_t: Tensor, pred: Tensor, t: Tensor) -> Tensor:
        """Turn a model prediction at level ``t`` back into an estimate of ``x0``.

        This is what makes the loss interpretable: raw target MSE is not comparable across noise
        levels or across schedules, ``x0`` MSE is (and feeds the PSNR the trainers log).

        Args:
            x_t: The noised input the prediction was made from, shaped like ``x0``.
            pred: The model's output, shaped like ``x_t``.
            t: The noise levels used to build ``x_t``.

        Returns:
            The implied ``x0``, shaped like ``x_t``.
        """
        alpha, sigma = self.broadcast(t, x_t.ndim)
        return self._to_x0(x_t, pred, alpha, sigma)


@dataclass(frozen=True)
class RectifiedFlow(NoiseSchedule):
    """Linear interpolation with a velocity target: ``x_t = (1 - t) x0 + t eps``, ``v = eps - x0``."""

    name: ClassVar[str] = "rectified_flow"

    def coefficients(self, t: Tensor) -> tuple[Tensor, Tensor]:
        return 1.0 - t, t

    def _target(self, x0: Tensor, eps: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        return eps - x0

    def _to_x0(self, x_t: Tensor, pred: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        # sigma == t, so this is the familiar x0 = noisy - t * v.
        return x_t - sigma * pred


@dataclass(frozen=True)
class CosineVP(NoiseSchedule):
    """MilliVid's shifted-cosine variance-preserving schedule with a v-prediction target.

    ``logsnr`` sweeps linearly in the cosine's angle from ``logsnr_max`` at ``t = 0`` down to
    ``logsnr_min`` at ``t = 1``, then ``alpha``/``sigma`` are the VP square roots of the implied
    signal and noise powers.

    Attributes:
        logsnr_min: log-SNR at ``t = 1`` (pure noise end).
        logsnr_max: log-SNR at ``t = 0`` (clean end).
        shift: Simple Diffusion's resolution shift, ``base_resolution / target_resolution``. It
            enters as ``+2 * log(shift)`` on the log-SNR, so ``shift < 1`` moves mass toward higher
            noise. Every released MilliVid config uses ``1.0``.

    Note:
        The log-SNR is clamped, so ``sigma(0)`` is 5.5e-4 at the default range, not 0. Keep the range
        when warm-starting from MilliVid weights.
    """

    name: ClassVar[str] = "cosine_vp"
    logsnr_min: float = -15.0
    logsnr_max: float = 15.0
    shift: float = 1.0

    def log_snr(self, t: Tensor) -> Tensor:
        """Return the log signal-to-noise ratio at ``t``."""
        t_min = math.atan(math.exp(-0.5 * self.logsnr_max))
        t_max = math.atan(math.exp(-0.5 * self.logsnr_min))
        return -2 * torch.log(torch.tan(t_min + t * (t_max - t_min))) + 2 * math.log(self.shift)

    def coefficients(self, t: Tensor) -> tuple[Tensor, Tensor]:
        log_snr = self.log_snr(t)
        return torch.sigmoid(log_snr).sqrt(), torch.sigmoid(-log_snr).sqrt()

    def _target(self, x0: Tensor, eps: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        return alpha * eps - sigma * x0

    def _to_x0(self, x_t: Tensor, pred: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        return alpha * x_t - sigma * pred


SCHEDULES: dict[str, type[NoiseSchedule]] = {s.name: s for s in (RectifiedFlow, CosineVP)}


def build_noise_schedule(cfg: Mapping[str, Any] | None) -> NoiseSchedule:
    """Build the schedule named by ``cfg.name``, defaulting to rectified flow.

    Args:
        cfg: The ``train.noise_schedule`` sub-block, or None. Recognized keys: ``name``, plus
            ``logsnr_min`` / ``logsnr_max`` / ``shift`` for ``cosine_vp``.

    Returns:
        The constructed schedule.

    Raises:
        ValueError: If ``name`` is not a known schedule.
    """
    cfg = cfg or {}
    name = str(cfg.get("name", RectifiedFlow.name))
    if name not in SCHEDULES:
        raise ValueError(f"train.noise_schedule.name must be one of {sorted(SCHEDULES)}, got {name!r}")

    if name == CosineVP.name:
        return CosineVP(
            logsnr_min=float(cfg.get("logsnr_min", -15.0)),
            logsnr_max=float(cfg.get("logsnr_max", 15.0)),
            shift=float(cfg.get("shift", 1.0)),
        )

    return RectifiedFlow()
