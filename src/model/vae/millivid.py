"""MilliVid image autoencoder behind the project's ``(encoder, decoder)`` VAE contract.

The released MilliVid autoencoder (``src/external/millivid``, ``autoencoder_*.ckpt``) is a per-frame
transformer, not a video VAE: 256x256 RGB -> 16x16 patch tokens -> 32 tanh-bounded channels (level 0 of
its pyramid). There is no temporal fold: at ``frame_stride`` 1 a window of ``T`` frames is
``(T, 32, 16, 16)`` fp16; ``frame_stride > 1`` keeps every ``frame_stride``-th frame. ``decode`` returns
one frame per latent frame, at the training resolution.

That resolution is not recoverable from the weights (sincos position embedding), so a checkpoint trained
at another grid must declare ``image_shape``. Whitening ``(z - mean) / std`` per channel is part of the
dataset contract; ``None`` = identity (raw tanh latents, |z| < 1).

Selected with ``kind: millivid`` in a ``configs/model/vae`` config (see :mod:`src.model.vae.registry`).
The submodule's ``source`` package is imported lazily: it is not on the project PYTHONPATH.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

__all__ = ["MillividVAEDecoder", "MillividVAEEncoder", "load_millivid_vae"]

MILLIVID_ROOT = Path(__file__).resolve().parents[2] / "external" / "millivid"
# The released autoencoder's training grid, used when a config does not declare one. Its position
# embedding is sincos, so nothing in the weights pins the input size; the weights are untrained on
# other grids, which is why the value has to come from the config.
IMAGE_SHAPE = (256, 256)


def _source():
    """Return MilliVid's ``model_autoencoder`` module, putting the submodule on ``sys.path`` once."""
    root = str(MILLIVID_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from source.model import model_autoencoder

    return model_autoencoder


def _stats(v, channels: int, fill: float) -> Tensor:
    """Expand ``None`` / a scalar / a sequence into a ``(channels,)`` float32 vector."""
    if v is None:
        return torch.full((channels,), fill, dtype=torch.float32)
    vals = [float(x) for x in v] if hasattr(v, "__len__") else [float(v)] * channels
    if len(vals) != channels:
        raise ValueError(f"latent stats must have {channels} channels, got {len(vals)}")
    return torch.tensor(vals, dtype=torch.float32)


def _autocast_dtype(device: torch.device) -> torch.dtype:
    """Return the autocast dtype for ``device``: bf16 where native, fp16 on pre-Ampere GPUs.

    Turing (e.g. RTX 2080 Ti, sm_75) has no native bf16, so PyTorch emulates it, which is several
    times slower than fp16 and further from the fp32 latents. Ampere and newer keep bf16, as does
    the CPU.
    """
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        return torch.float16
    return torch.bfloat16


class MillividVAEEncoder(nn.Module):
    """Encode ``(B, T, 3, H, W)`` 0-1 frames to ``(B, T', C, lH, lW)`` fp16 whitened level-0 latents.

    The level-0 grid is ``image_shape / patch_shape``, 16x16 for the released 256/16 pair. Frames
    arriving at another resolution are resampled to ``cfg.image_shape``.

    Args:
        encoder: MilliVid ``Encoder`` carrying the released weights.
        mean: Per-channel latent mean subtracted on encode; ``None`` = 0.
        std: Per-channel latent std divided on encode; ``None`` = 1.
        frame_stride: Pixel frames per latent frame (module docstring).
        chunk: Frames per transformer forward.

    Attributes:
        temporal_stride: ``frame_stride``; the offline encoder writes it to ``metadata.json``.
        z_dim: Latent channels (32 for the released checkpoint).
    """

    def __init__(self, encoder: nn.Module, mean=None, std=None, frame_stride: int = 1, chunk: int = 64):
        super().__init__()
        self.encoder = encoder
        self.cfg = encoder.cfg
        self.z_dim = int(self.cfg.latent_channels)
        self.temporal_stride = int(frame_stride)
        self.chunk = int(chunk)
        self.register_buffer("mean", _stats(mean, self.z_dim, 0.0))
        self.register_buffer("std", _stats(std, self.z_dim, 1.0))

    @torch.no_grad()
    def encode(self, frames01: Tensor) -> Tensor:
        m = _source()
        device = self.mean.device
        B = frames01.shape[0]
        x = frames01[:, :: self.temporal_stride].flatten(0, 1).to(device, torch.float32)  # (B*T', 3, H, W)
        if tuple(x.shape[-2:]) != tuple(self.cfg.image_shape):
            x = F.interpolate(
                x, size=self.cfg.image_shape, mode="bilinear", align_corners=False, antialias=True
            )

        out = []
        with torch.autocast(device.type, dtype=_autocast_dtype(device)):
            for c in x.split(self.chunk):
                patches, indices = m.patchify(c, self.cfg)
                tokens = self.encoder(patches, indices)  # (n, tokens over all levels, C)
                out.append(m.unpatchify(tokens[..., None, None], self.cfg, limit=1)[0].float())  # level 0

        z = torch.cat(out)  # (B*T', C, lH, lW)
        z = (z - self.mean.view(1, -1, 1, 1)) / self.std.view(1, -1, 1, 1)
        return z.view(B, -1, *z.shape[1:]).to(torch.float16)

    forward = encode


class MillividVAEDecoder(nn.Module):
    """Decode ``(B, T', C, lH, lW)`` whitened latents to ``(B, T', 3, H, W)`` RGB in ``[-1, 1]``.

    ``(H, W)`` is the ``image_shape`` the pair was loaded with; ``(lH, lW)`` is that over the patch.

    Called like the Wan decoder, ``dec(z, *[None] * 55) -> (pixels, cache)``: the cache arguments
    are accepted and handed back untouched so call sites need not know which VAE they hold.

    Args:
        decoder: MilliVid ``Decoder`` carrying the released weights.
        mean: Per-channel latent mean added back on decode; ``None`` = 0.
        std: Per-channel latent std multiplied back on decode; ``None`` = 1.
        chunk: Frames per transformer forward.
    """

    def __init__(self, decoder: nn.Module, mean=None, std=None, chunk: int = 32):
        super().__init__()
        self.decoder = decoder
        self.cfg = decoder.cfg
        self.z_dim = int(self.cfg.latent_channels)
        self.chunk = int(chunk)
        self.register_buffer("mean", _stats(mean, self.z_dim, 0.0))
        self.register_buffer("std", _stats(std, self.z_dim, 1.0))
        self._indices: Tensor | None = None

    def _token_layout(self, device) -> Tensor:
        """Return the ``(1, S, 3)`` (level, h, w) index of every token slot, in patchify order."""
        if self._indices is None or self._indices.device != device:
            dummy = torch.zeros((1, 3, *self.cfg.image_shape), device=device)
            self._indices = _source().patchify(dummy, self.cfg)[1]
        return self._indices

    @torch.no_grad()
    def forward(self, z: Tensor, *feat_cache):
        m = _source()
        device = self.mean.device
        B, T = z.shape[:2]
        z = z.to(device, torch.float32).flatten(0, 1)
        z = z * self.std.view(1, -1, 1, 1) + self.mean.view(1, -1, 1, 1)
        idx = self._token_layout(device)
        n0 = self.cfg.base_num_tokens  # level-0 slots; the coarser levels stay zero, as in training

        out = []
        with torch.autocast(device.type, dtype=_autocast_dtype(device)):
            for c in z.split(self.chunk):
                n = c.shape[0]
                tokens = torch.zeros((n, idx.shape[1], self.z_dim), device=device, dtype=torch.float32)
                tokens[:, :n0] = rearrange(c, "n c h w -> n (h w) c")
                level = torch.zeros((n,), dtype=torch.int32, device=device)
                patches = self.decoder(tokens, idx.expand(n, -1, -1), level)
                out.append(m.unpatchify(patches, self.cfg, limit=1)[0].float())

        x = torch.cat(out).clamp_(0, 1).mul_(2).sub_(1)  # (B*T', 3, H, W)
        return x.view(B, T, *x.shape[1:]), list(feat_cache)


def load_millivid_vae(vae_path, mean=None, std=None, frame_stride: int = 1, image_shape=None, device=None):
    """Load the frozen MilliVid autoencoder as ``(encoder, decoder)`` wrappers.

    Args:
        vae_path: An ``autoencoder_*.ckpt`` / ``<step>.ckpt`` (``state["model"]`` with ``encoder.``
            and ``decoder.`` keys). Level, patch and channel counts are read from its weights.
        mean: Per-channel latent mean the latents are written with; ``None`` = 0.
        std: As ``mean``; ``None`` = 1.
        frame_stride: Pixel frames per latent frame; 1 = every frame (module docstring).
        image_shape: The grid the checkpoint was trained on, as ``(height, width)``; ``None`` =
            :data:`IMAGE_SHAPE`. Not inferable from the weights, so a non-256 checkpoint must
            declare it or its latents come out at the wrong resolution (module docstring).
        device: Target device; ``None`` = the current CUDA device, or CPU without one.

    Returns:
        The ``(encoder, decoder)`` pair, frozen and in eval mode.

    Raises:
        ValueError: If ``image_shape`` does not tile into whole patches at every pyramid level,
            which would make ``patchify`` drop pixels off the right and bottom edges of the coarse
            levels.
    """
    m = _source()
    state = torch.load(vae_path, map_location="cpu", mmap=True, weights_only=False)["model"]
    levels = int(state["encoder.level_embedding.weight"].shape[0])
    channels = int(state["encoder.bottleneck.weight"].shape[0])
    patch = int(round((state["encoder.patchify.weight"].shape[1] // 3) ** 0.5))
    shape = IMAGE_SHAPE if image_shape is None else tuple(int(v) for v in image_shape)
    # patchify halves both axes per level and always cuts patch x patch tiles out of the result.
    step = patch * 2 ** (levels - 1)
    if any(side % step for side in shape):
        raise ValueError(
            f"image_shape {shape} must be a multiple of {step} (patch {patch} x 2^{levels - 1} levels)"
        )
    cfg = m.ModelAutoencoderCfg(
        levels, shape, (patch, patch), channels, "autoencoder", 0.0, Path(), Path(), "adaptive"
    )

    def half(prefix: str) -> dict:
        return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}

    encoder, decoder = m.Encoder(cfg), m.Decoder(cfg)
    encoder.load_state_dict(half("encoder."))
    decoder.load_state_dict(half("decoder."))
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")

    enc = MillividVAEEncoder(encoder, mean, std, frame_stride).to(device).eval().requires_grad_(False)
    dec = MillividVAEDecoder(decoder, mean, std).to(device).eval().requires_grad_(False)
    print(
        f"[millivid] loaded {Path(str(vae_path)).name}: {levels} levels, {channels} ch, patch {patch}, "
        f"image {shape[0]}x{shape[1]} -> latent {cfg.latent_shape[0]}x{cfg.latent_shape[1]}, "
        f"frame_stride {frame_stride}"
    )
    return enc, dec
