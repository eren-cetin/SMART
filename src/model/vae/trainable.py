"""Trainable Wan-VAE for finetuning.

:func:`src.model.vae.vae.load_vae` loads the VAE in fp16, ``.eval()`` and
``requires_grad_(False)``, which suits inference but not finetuning. This module builds the
same ``WanVAE_`` for training instead, and adds what the upstream API drops:
``WanVAE_.encode`` returns only ``mu``, so there is no ``log_var`` to build a KL term from.

The chunked ``feat_cache`` path is required. ``Resample.forward`` applies the temporal
stride-2 ``time_conv`` only inside ``if feat_cache is not None``, so a full-sequence pass
with ``feat_cache=None`` silently skips temporal compression (``T=5`` gives latent ``T'=5``
instead of 2). Every function here goes through the cached path, which is also why gradient
checkpointing must stay off, see :mod:`src.training.train_vae`.

Do not call ``WanVAE_.forward``: it invokes ``self.encode(x)`` with one argument while
``encode`` requires ``(x, scale)``, so it raises on any input.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from wan.modules.vae import WanVAE_, _video_vae

from .latent_stats import LATENT_MEAN, LATENT_STD, latent_scale

__all__ = [
    "LATENT_MEAN",
    "LATENT_STD",
    "VaeReconstructor",
    "build_trainable_vae",
    "decode_latents",
    "encode_mu_logvar",
    "kl_loss",
    "latent_scale",
    "vae_reconstruct",
]


def build_trainable_vae(cfg: DictConfig) -> WanVAE_:
    """Load ``Wan2.1_VAE.pth`` as an fp32, gradient-carrying module.

    Args:
        cfg: The ``model`` config block. Reads ``vae_path``, ``z_dim``, and the
            ``train_encoder`` / ``train_decoder`` switches.

    Returns:
        A ``WanVAE_`` in train mode whose frozen halves have ``requires_grad=False``.
        ``conv1`` belongs to the encoder (it produces mu/log_var) and ``conv2`` to the
        decoder, so each is gated with its own half.

    Raises:
        ValueError: If both ``train_encoder`` and ``train_decoder`` are false.
    """
    model = _video_vae(pretrained_path=str(cfg.vae_path), z_dim=int(cfg.get("z_dim", 16)))
    model.float().train()

    model.requires_grad_(False)
    if bool(cfg.get("train_encoder", True)):
        model.encoder.requires_grad_(True)
        model.conv1.requires_grad_(True)
    if bool(cfg.get("train_decoder", True)):
        model.conv2.requires_grad_(True)
        model.decoder.requires_grad_(True)

    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("model.train_encoder and model.train_decoder are both false: nothing to train")

    return model


def encode_mu_logvar(model: WanVAE_, x: Tensor, scale: list[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """Encode ``(B, 3, T, H, W)`` in ``[-1, 1]``, keeping ``log_var``.

    Mirrors ``WanVAE_.encode`` exactly -- the ``1, 4, 4, ...`` causal temporal split and the
    ``clear_cache()`` at both ends -- and only differs by returning ``log_var`` instead of
    discarding it.

    Returns:
        ``(mu_norm, mu_raw, log_var)``: the whitened latent the rest of the repo consumes,
        and the un-normalized pair the KL term needs. Latent time is ``1 + (T - 1) // 4``.
    """
    model.clear_cache()
    t = x.shape[2]
    out = None
    for i in range(1 + (t - 1) // 4):
        model._enc_conv_idx = [0]
        chunk = x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
        enc = model.encoder(chunk, feat_cache=model._enc_feat_map, feat_idx=model._enc_conv_idx)
        out = enc if out is None else torch.cat([out, enc], dim=2)

    mu_raw, log_var = model.conv1(out).chunk(2, dim=1)
    z = model.z_dim
    mu_norm = (mu_raw - scale[0].view(1, z, 1, 1, 1)) * scale[1].view(1, z, 1, 1, 1)
    model.clear_cache()
    return mu_norm, mu_raw, log_var


def decode_latents(model: WanVAE_, z: Tensor, scale: list[Tensor]) -> Tensor:
    """Decode whitened latents ``(B, 16, T', H', W')`` to ``(B, 3, T, H, W)`` in ``[-1, 1]``."""
    return model.decode(z, scale)


def vae_reconstruct(
    model: WanVAE_, frames01: Tensor, scale: list[Tensor], deterministic: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Run a full encode-sample-decode pass on ``[0, 1]`` frames.

    Args:
        model: A :func:`build_trainable_vae` module.
        frames01: ``(B, T, 3, H, W)`` in ``[0, 1]`` -- the maze loader's ``image`` layout.
        scale: From :func:`latent_scale`, on the same device/dtype as the input.
        deterministic: Use ``mu`` directly instead of sampling. The pretrained checkpoint
            emits ``log_var`` around -25..-12 (sigma ~ 1e-5), so the two paths are
            numerically almost identical until KL pulls the variance up.

    Returns:
        ``(recon, mu_raw, log_var)`` with ``recon`` as ``(B, T, 3, H, W)`` in ``[-1, 1]``.
    """
    x = frames01.movedim(2, 1).mul(2.0).sub(1.0)  # (B, T, 3, H, W) 0-1 -> (B, 3, T, H, W) -1..1
    mu_norm, mu_raw, log_var = encode_mu_logvar(model, x, scale)

    if deterministic:
        z = mu_norm
    else:
        # Sample in the VAE's native space, then apply the same whitening encode applies to
        # mu -- scaling the noise by 1/std, not leaving it at native magnitude.
        sigma = torch.exp(0.5 * log_var.clamp(-30.0, 20.0))
        noise = sigma * torch.randn_like(sigma)
        z = mu_norm + noise * scale[1].view(1, model.z_dim, 1, 1, 1)

    recon = decode_latents(model, z, scale)  # (B, 3, T, H, W)
    return recon.movedim(1, 2), mu_raw, log_var


class VaeReconstructor(nn.Module):
    """Wrap the VAE in an ``nn.Module`` whose ``forward`` DDP can hook.

    The training pass calls ``model.encoder`` / ``conv1`` / ``decode`` directly rather than
    ``WanVAE_.forward`` (which is broken upstream), and DDP only registers gradient reduction
    for work done inside the wrapped module's ``forward``. Wrapping here keeps the inner
    ``WanVAE_`` reachable as ``.vae``, so checkpoints stay bare Wan-VAE state dicts with no
    ``vae.`` key prefix and load directly with ``load_vae``.

    Attributes:
        vae: The wrapped :class:`WanVAE_`; save/load and optimizer setup target this.
    """

    def __init__(self, vae: WanVAE_):
        super().__init__()
        self.vae = vae

    def forward(self, frames01: Tensor, scale: list[Tensor], deterministic: bool = False):
        return vae_reconstruct(self.vae, frames01, scale, deterministic=deterministic)


def kl_loss(mu_raw: Tensor, log_var: Tensor) -> Tensor:
    """Return the KL to ``N(0, I)``, summed over channel/space, averaged over batch and latent time.

    Computed on the un-normalized ``mu``: the ``LATENT_MEAN``/``LATENT_STD`` constants are
    empirical whitening statistics for the diffusion model, not part of the VAE's prior.

    Averaging over latent time (rather than summing) keeps the term's magnitude independent
    of clip length, so one ``lambda_kl`` holds across every entry in ``train.frame_buckets``.
    """
    per_elem = -0.5 * (1.0 + log_var - mu_raw.pow(2) - log_var.exp())
    return per_elem.sum(dim=(1, 3, 4)).mean()
