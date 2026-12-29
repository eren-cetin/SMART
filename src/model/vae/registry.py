"""Pick a VAE by ``kind``: the switch every ``configs/model/vae`` member goes through.

Both kinds hand back the same ``(encoder, decoder)`` pair the rest of the code consumes --
``vae_encode(encoder, frames01)`` on the way in, ``decoder(z, *[None] * 55) -> (pixels, cache)``
on the way out -- but their latent spaces are unrelated, so shards written by one member are only
decodable by that member::

    kind      module                  latent per window of T frames               latent j covers
    wan       src.model.vae.vae       (1 + (T-1)//4, 16, H/8, W/8) fp16           frames 4j-3..4j (causal fold)
    millivid  src.model.vae.millivid  (1 + (T-1)//frame_stride, 32, lH, lW) fp16  frame frame_stride*j

A member selects a kind with ``kind:``; a member without one is a Wan checkpoint.
:mod:`src.model.vae.vae_utils` is the cached entry point callers use.
"""

from __future__ import annotations

__all__ = ["VAE_KINDS", "build_vae"]

VAE_KINDS = ("wan", "millivid")


def build_vae(kind: str, vae_path, mean=None, std=None, frame_stride: int | None = None, image_shape=None):
    """Load ``(encoder, decoder)`` for one ``model/vae`` member.

    Args:
        kind: One of :data:`VAE_KINDS`.
        vae_path: Checkpoint path.
        mean: Per-channel latent whitening mean; ``None`` = the kind's default.
        std: As ``mean``.
        frame_stride: Pixel frames per latent frame; millivid only (Wan's fold is fixed at 4).
        image_shape: The grid the checkpoint was trained on; millivid only, where it is not
            inferable from the weights (the Wan-VAE is fully convolutional and takes any size).

    Returns:
        The ``(encoder, decoder)`` pair.

    Raises:
        ValueError: If ``kind`` is unknown, or a millivid-only option is given for another kind.
    """
    if kind == "wan":
        if frame_stride is not None:
            raise ValueError("frame_stride is a millivid option; the Wan-VAE temporal fold is fixed at 4")
        if image_shape is not None:
            raise ValueError("image_shape is a millivid option; the Wan-VAE is resolution-agnostic")
        from .vae import load_vae

        return load_vae(vae_path, mean=mean, std=std)

    if kind == "millivid":
        from .millivid import load_millivid_vae

        kw = {} if frame_stride is None else {"frame_stride": int(frame_stride)}
        if image_shape is not None:
            kw["image_shape"] = tuple(image_shape)
        return load_millivid_vae(vae_path, mean=mean, std=std, **kw)

    raise ValueError(f"model/vae kind must be one of {VAE_KINDS}, got {kind!r}")
