"""Cached VAE loading and encoding: the entry point callers use for any ``model/vae`` member."""

import os
from pathlib import Path

import torch

from src.model.vae.latent_stats import resolve_latent_stats
from src.model.vae.millivid import MillividVAEEncoder
from src.model.vae.registry import build_vae

__all__ = ["_get_vae_decoder", "_get_vae_encoder", "vae_encode", "vae_from_cfg"]

# Cache keyed by (kind, path, resolved mean, std, frame_stride, image_shape), so two checkpoints
# or two whitening pairs never share an entry.
_vae_cache: dict = {}


def _key(kind, vae_path, mean, std, frame_stride, image_shape):
    m = tuple(mean) if mean is not None and hasattr(mean, "__len__") else mean
    s = tuple(std) if std is not None and hasattr(std, "__len__") else std
    shape = None if image_shape is None else tuple(int(v) for v in image_shape)
    # abspath, not the raw string: a config's ${oc.env:PWD}/... and a hand-written relative path
    # name the same checkpoint and must not load it twice. No symlink resolution -- the HF cache
    # points snapshots at blobs, and the basename is what selects the stats.
    return (kind, os.path.abspath(str(vae_path)), m, s, frame_stride, shape)


def _load_pair(vae_path, mean=None, std=None, kind="wan", frame_stride=None, image_shape=None):
    """Load and cache ``(encoder, decoder)`` for one checkpoint, with its latent whitening.

    ``kind`` picks the VAE family (:mod:`src.model.vae.registry`). For Wan the stats are resolved
    from the checkpoint before the load, so an unknown or contradictory pair raises rather than
    being swallowed by the ``except`` below, which exists so a missing VAE file disables the
    video panel instead of stopping training. Other kinds take the stats as given (None = identity).
    Only a successful load is cached; a failed one returns ``(None, None)`` and is retried next time.
    """
    if kind == "wan":
        mean, std = resolve_latent_stats(vae_path, mean, std)
    k = _key(kind, vae_path, mean, std, frame_stride, image_shape)
    if k in _vae_cache:
        return _vae_cache[k]

    try:
        from accelerate import PartialState

        PartialState()
        pair = build_vae(
            kind, vae_path, mean=mean, std=std, frame_stride=frame_stride, image_shape=image_shape
        )
        if mean is not None or std is not None:
            stats = "checkpoint-specific"
        else:
            stats = "stock" if kind == "wan" else "identity"
        print(f"[vae] loaded {kind} {Path(str(vae_path)).name} (whitening: {stats})")
    except Exception as e:  # noqa: BLE001 -- a missing VAE disables videos, never kills training
        print(f"[vae] VAE load failed (decoded-video panel disabled): {e}")
        return None, None  # not cached: the next call tries again

    _vae_cache[k] = pair
    return pair


def _get_vae_decoder(vae_path, mean=None, std=None, kind="wan", frame_stride=None, image_shape=None):
    """Lazy-load the VAE decoder once per (kind, checkpoint, stats) tuple.

    Args:
        vae_path: Checkpoint path; for Wan its basename selects the latent whitening.
        mean: Per-channel latent mean the latents were written with; ``None`` resolves it from
            ``vae_path`` via :func:`resolve_latent_stats` (Wan) or means identity (millivid).
        std: As ``mean``.
        kind: VAE family, ``wan`` (default) or ``millivid``: a config member's ``kind`` key.
        frame_stride: Millivid only: pixel frames per latent frame.
        image_shape: Millivid only: the grid the checkpoint was trained on.

    Returns:
        The cached VAE decoder, or ``None`` if loading failed.
    """
    return _load_pair(vae_path, mean, std, kind, frame_stride, image_shape)[1]


def _get_vae_encoder(vae_path, mean=None, std=None, kind="wan", frame_stride=None, image_shape=None):
    """Lazy-load the VAE encoder once per (kind, checkpoint, stats) tuple; args as the decoder's.

    Returns:
        The cached VAE encoder, or ``None`` if loading failed.
    """
    return _load_pair(vae_path, mean, std, kind, frame_stride, image_shape)[0]


def vae_from_cfg(evaluate_cfg):
    """Load ``(encoder, decoder)`` for the ``model/vae`` member a config block carries.

    Reads ``kind`` / ``vae_path`` / ``latent_mean`` / ``latent_std`` / ``frame_stride`` /
    ``image_shape`` from a run config's ``evaluate`` block, or the root of an encode config
    (``model/vae@_global_``). For Wan the stats are verified against the registry; other kinds
    take them as given.

    Args:
        evaluate_cfg: The block holding the member's keys (``kind`` absent = ``wan``).

    Returns:
        ``(encoder, decoder)``, or ``(None, None)`` if loading failed. Cached across calls.
    """
    return _load_pair(
        evaluate_cfg.get("vae_path", None),
        evaluate_cfg.get("latent_mean", None),
        evaluate_cfg.get("latent_std", None),
        str(evaluate_cfg.get("kind", "wan")),
        evaluate_cfg.get("frame_stride", None),
        evaluate_cfg.get("image_shape", None),
    )


@torch.no_grad()
def vae_encode(encoder, frames01: "torch.Tensor") -> "torch.Tensor":
    """Encode 0-1 RGB frames to latents with whichever encoder :func:`_get_vae_encoder` returned.

    Args:
        encoder: A Wan ``VAEEncoderWrapper`` or a ``MillividVAEEncoder``.
        frames01: ``(B, T, 3, H, W)`` in ``[0, 1]``.

    Returns:
        ``(B, T', C, lH, lW)`` float16 latents: Wan ``(1 + (T-1)//4, 16, H/8, W/8)`` (4x temporal +
        8x spatial compression); millivid ``(1 + (T-1)//frame_stride, 32, lH, lW)`` with the grid
        fixed by the member's ``image_shape`` over the checkpoint's patch size.
    """
    if isinstance(encoder, MillividVAEEncoder):
        return encoder.encode(frames01)

    dtype = next(encoder.parameters()).dtype
    # (B, T, 3, H, W) 0-1 -> (B, 3, T, H, W) in [-1, 1]
    pixel = frames01.movedim(2, 1).mul(2.0).sub(1.0).to(dtype)
    latents, _ = encoder(pixel, [None] * 55)  # (B, 16, T', lH, lW)
    return latents.transpose(1, 2)  # (B, T', 16, lH, lW)
