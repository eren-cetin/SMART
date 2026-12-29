"""Timestep sampling for flow-matching / Diffusion Forcing training.

Produces per-(batch, frame) timesteps, so every predicted frame gets its own noise level. A draw goes
through one of four density schemes (the diffusers ``compute_density_for_timestep_sampling``
weighting schemes) and then the Wan flow-matching shift. The shift is additive in logit space
(``logit(apply_wan_shift(t, s)) = logit(t) + ln s``), so ``wan_shift`` and ``logit_mean`` act on the same
quantity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from omegaconf import DictConfig

from src.diffusion.wan_shift import apply_wan_shift


@torch.no_grad()
def sample_t(
    batch_size: int,
    n_frames: int,
    device: torch.device,
    cfg: DictConfig | Mapping[str, Any],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample per-(batch, frame) timesteps in ``[eps, 1 - eps]`` for Diffusion Forcing.

    Args:
        batch_size: Number of independent scenes per batch.
        n_frames: Number of predicted frames per scene (= T - 1 under
            Diffusion Forcing's next-frame protocol).
        device: Target device.
        cfg: Sampling config; all keys optional:

              sampling_method: "logit_normal" | "uniform" | "mode" | "cosmap" (default "logit_normal").
              logit_mean, logit_std: logit-normal parameters (default 0.0, 1.0).
              mode_scale: scale for "mode" weighting (default 1.29, the diffusers default).
              wan_shift: Wan flow-matching shift (default 1.0).
              uniform_mix: probability that a draw comes from ``Uniform[0, 1)`` instead (default 0.0;
                adds near-clean mass that logit-normal lacks).
              eps: clamp distance from 0 and 1 (default 1e-3).
        generator: Optional ``torch.Generator`` for deterministic sampling
            (used by per-scene-seeded eval).

    Returns:
        ``(batch_size, n_frames)`` fp32 timesteps on ``device``.
    """
    sampling_method = cfg.get("sampling_method", "logit_normal")
    logit_mean = float(cfg.get("logit_mean", 0.0))
    logit_std = float(cfg.get("logit_std", 1.0))
    mode_scale = float(cfg.get("mode_scale", 1.29))
    shift = float(cfg.get("wan_shift", 1.0))
    uniform_mix = float(cfg.get("uniform_mix", 0.0))
    eps = float(cfg.get("eps", 1e-3))

    shape = (batch_size, n_frames)
    if sampling_method == "logit_normal":
        z = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        t = torch.sigmoid(z * logit_std + logit_mean)
    elif sampling_method == "uniform":
        t = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
    elif sampling_method == "mode":
        u = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
        t = 1.0 - u - mode_scale * (torch.cos(math.pi / 2.0 * u) ** 2 - 1.0 + u)
    elif sampling_method == "cosmap":
        u = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
        t = 1.0 - 1.0 / (torch.tan(math.pi / 2.0 * u) + 1.0)
    else:
        raise ValueError(
            f"Unknown sampling_method: {sampling_method}. Expects logit_normal, uniform, mode, cosmap."
        )

    # Mixed in before the shift so the shift reparameterizes the whole marginal. Guarded so
    # uniform_mix=0.0 draws nothing and leaves the RNG stream untouched.
    if uniform_mix > 0.0:
        pick = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
        u = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
        t = torch.where(pick < uniform_mix, u, t)

    t = apply_wan_shift(t, shift)
    return t.clamp_(min=eps, max=1.0 - eps)


@torch.no_grad()
def sample_chunk_t(
    batch_size: int,
    num_chunks: int,
    device: torch.device,
    cfg: DictConfig | Mapping[str, Any],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample per-(batch, chunk) timesteps via the SANA-WM diffusion-forcing mixture.

    Draws i.i.d. base timesteps with :func:`sample_t`, then, per batch element, applies
    one of four structured per-chunk noise schedules (following SANA-WM):

      * ``same_t``: all chunks share one noise level.
      * ``incremental``: noise increases across chunks; chunk 0 is the cleanest.
      * ``last_chunk_anchor``: only the last chunk carries noise; earlier chunks are clean.
      * ``teacher_forcing_clean``: a random-length leading prefix is clean, the rest keep their draws.

    "Clean" means ``t = eps``. When ``cfg.chunk_mixture`` is absent / disabled, or ``num_chunks == 1``, this reduces
    to plain i.i.d. :func:`sample_t`.

    Args:
        batch_size: Number of independent scenes per batch.
        num_chunks: Number of generation chunks per scene.
        device: Target device.
        cfg: The ``t_sampling`` config (see :func:`sample_t`), optionally carrying a
            ``chunk_mixture`` sub-block with ``enabled`` and the four mode probabilities
            ``same_t / incremental / last_chunk_anchor / teacher_forcing_clean``.
        generator: Optional ``torch.Generator`` for deterministic sampling.

    Returns:
        ``(batch_size, num_chunks)`` fp32 timesteps in ``[eps, 1 - eps]`` on ``device``.
    """
    base = sample_t(batch_size, num_chunks, device, cfg, generator)  # (B, C) i.i.d.

    mix = cfg.get("chunk_mixture", None)
    if mix is None or not bool(mix.get("enabled", False)) or num_chunks == 1:
        return base

    eps = float(cfg.get("eps", 1e-3))
    probs = torch.tensor(
        [
            float(mix.get("same_t", 0.1)),
            float(mix.get("incremental", 0.4)),
            float(mix.get("last_chunk_anchor", 0.4)),
            float(mix.get("teacher_forcing_clean", 0.1)),
        ],
        device=device,
        dtype=torch.float32,
    )
    probs = probs / probs.sum()
    u = torch.rand(batch_size, device=device, generator=generator)
    mode = torch.bucketize(u, torch.cumsum(probs, dim=0)[:-1])  # (B,) in {0,1,2,3}
    cols = torch.arange(num_chunks, device=device)

    # mode 0 -- same_t: broadcast each scene's first-chunk draw across all chunks.
    same_t = base[:, :1].expand(-1, num_chunks)

    # mode 1 -- incremental: multiply the chunk-0 anchor down by uniforms, then flip so the
    # first chunk is the most-decayed (cleanest) and the last carries the anchor's noise.
    r = torch.rand(batch_size, num_chunks - 1, device=device, generator=generator)
    cumprod = torch.cumprod(r, dim=1)  # (B, C-1)
    seq = torch.cat([base[:, :1], base[:, :1] * cumprod], dim=1)  # decreasing
    incremental = seq.flip(1).clamp(min=eps, max=1.0 - eps)

    # mode 2 -- last_chunk_anchor: only the last chunk is noised; earlier chunks ~clean.
    last_anchor = torch.full_like(base, eps)
    last_anchor[:, -1] = base[:, -1]

    # mode 3 -- teacher_forcing_clean: a random leading prefix is ~clean, rest keep base.
    prefix_len = torch.randint(1, num_chunks, (batch_size, 1), device=device, generator=generator)
    clean_prefix = cols[None, :] < prefix_len
    tf_clean = torch.where(clean_prefix, torch.full_like(base, eps), base)

    m = mode[:, None]
    out = torch.where(m == 0, same_t, base)
    out = torch.where(m == 1, incremental, out)
    out = torch.where(m == 2, last_anchor, out)
    out = torch.where(m == 3, tf_clean, out)
    return out
