"""Wan2.1 VAE encoder / decoder wrappers with an explicit ``feat_cache``, adapted from Wan."""

import gc
import time
from pathlib import Path

import torch
import torch.nn as nn
from wan.modules.vae import AttentionBlock, CausalConv3d, Resample, ResidualBlock, RMS_norm, WanVAE

from .latent_stats import LATENT_MEAN, LATENT_STD

__all__ = ["VAEEncoderWrapper", "VAEDecoderWrapper"]

CACHE_T = 2


class VAEDecoder3d(nn.Module):
    """Wan-VAE decoder that threads an explicit ``feat_cache`` through its causal convolutions."""

    def __init__(
        self,
        dim=96,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_upsample=[True, True, False],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample
        self.cache_t = 2
        self.decoder_conv_num = 32

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)

        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            # residual (+attention) blocks
            if i == 1 or i == 2 or i == 3:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # upsample block
            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, 3, 3, padding=1)
        )

    def forward(self, x: torch.Tensor, feat_cache: list[torch.Tensor]):
        feat_idx = [0]
        # conv1
        idx = feat_idx[0]

        cache_x = x[:, :, -self.cache_t :, :, :].clone()
        if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat(
                [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
            )

        x = self.conv1(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1

        # middle
        for idx, layer in enumerate(self.middle):
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # upsamples
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx)

        # head
        for idx, layer in enumerate(self.head):
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                b, c, t, h, w = x.shape
                cache_x = torch.zeros(b, c, self.cache_t, h, w, device=x.device, dtype=x.dtype)
                fill_cache_x = x[:, :, -self.cache_t :, :, :].clone()
                cache_x[:, :, -fill_cache_x.shape[2] :, :, :] = fill_cache_x
                if fill_cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), fill_cache_x], dim=2
                    )

                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x, feat_cache


class VAEEncoderWrapper(nn.Module):
    """Wan-VAE encoder returning whitened ``mu`` for ``(B, 3, T, H, W)`` pixels in ``[-1, 1]``.

    Args:
        vae: The loaded ``WanVAE`` whose encoder is wrapped.
        mean: Per-channel latent mean; ``None`` = the stock Wan constants.
        std: Per-channel latent std; ``None`` = the stock Wan constants.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, vae, mean=None, std=None):
        super().__init__()
        self.encoder = vae.model.encoder
        self.conv1 = vae.model.conv1
        # Buffers (not plain tensors) so they follow .to(dtype)/.to(device) with the module.
        self.register_buffer(
            "mean", torch.tensor(LATENT_MEAN if mean is None else list(mean), dtype=torch.float32)
        )
        self.register_buffer(
            "std", torch.tensor(LATENT_STD if std is None else list(std), dtype=torch.float32)
        )
        self.z_dim = 16

    def forward(self, z: torch.Tensor, feat_cache: list[torch.Tensor], stream: bool = False):
        device, dtype = z.device, z.dtype
        scale = [self.mean.to(dtype=dtype), 1.0 / self.std.to(dtype=dtype)]

        # cache
        t = z.shape[2]
        iter_ = 1 + (t - 1) // 4
        # Split the encoder input along time into chunks of 1, 4, 4, 4, ... frames.
        offset = 1
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0 and feat_cache[0] is None:
                out = self.encoder(z[:, :, :1, :, :], feat_cache=feat_cache, feat_idx=self._enc_conv_idx)
            else:
                slice_start = i - 1
                if stream:
                    offset = 0
                    slice_start = i

                out_ = self.encoder(
                    z[:, :, offset + 4 * slice_start : offset + 4 * (slice_start + 1), :, :],
                    feat_cache=feat_cache,
                    feat_idx=self._enc_conv_idx,
                )
                if i == 0 and stream:
                    out = out_
                else:
                    out = torch.cat([out, out_], 2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        return mu, feat_cache


class VAEDecoderWrapper(nn.Module):
    """Wan-VAE decoder mapping whitened ``(B, T', C, H', W')`` latents to pixels in ``[-1, 1]``.

    Called as ``decoder(z, *feat_cache) -> (pixels, feat_cache)`` and decodes one latent frame at a
    time, so the temporal upsampling runs through the cached path.

    Args:
        mean: Per-channel latent mean; ``None`` = the stock Wan constants.
        std: Per-channel latent std; ``None`` = the stock Wan constants.
    """

    std: torch.Tensor

    def __init__(self, mean=None, std=None):
        super().__init__()
        self.decoder = VAEDecoder3d()
        self.register_buffer(
            "mean", torch.tensor(LATENT_MEAN if mean is None else list(mean), dtype=torch.float32)
        )
        self.register_buffer(
            "std", torch.tensor(LATENT_STD if std is None else list(std), dtype=torch.float32)
        )
        self.z_dim = 16
        self.conv2 = CausalConv3d(self.z_dim, self.z_dim, 1)

    def forward(self, z: torch.Tensor, *feat_cache: list[torch.Tensor]):
        # from [batch_size, num_frames, num_channels, height, width]
        # to [batch_size, num_channels, num_frames, height, width]
        z = z.permute(0, 2, 1, 3, 4)
        feat_cache = list(feat_cache)

        device, dtype = z.device, z.dtype
        scale = [self.mean.to(dtype=dtype), 1.0 / self.std.to(dtype=dtype)]

        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = self.conv2(z)
        for i in range(iter_):
            if i == 0:
                out, feat_cache = self.decoder(x[:, :, i : i + 1, :, :], feat_cache=feat_cache)
            else:
                out_, feat_cache = self.decoder(x[:, :, i : i + 1, :, :], feat_cache=feat_cache)
                out = torch.cat([out, out_], 2)

        out = out.float().clamp_(-1, 1)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        out = out.permute(0, 2, 1, 3, 4)
        return out, feat_cache


def load_vae(vae_path: Path, mean=None, std=None):
    """Load the frozen fp16 Wan-VAE encoder and decoder wrappers on the current CUDA device.

    Args:
        vae_path: Path to a Wan-VAE state dict.
        mean: Per-channel latent mean; None = the stock Wan constants. Must match the
            statistics the latents being decoded were written with.
        std: Per-channel latent std; None = stock.

    Returns:
        ``(encoder, decoder)``.
    """
    t_start = time.time()

    vae_dtype = torch.float16
    vae = WanVAE(vae_pth=vae_path, dtype=vae_dtype)
    vae_encoder = VAEEncoderWrapper(vae, mean=mean, std=std)

    vae_decoder = VAEDecoderWrapper(mean=mean, std=std)

    # Load VAE state dict directly to GPU to avoid CPU RAM pressure in multi-process setups
    _device = f"cuda:{torch.cuda.current_device()}"
    vae_state_dict = torch.load(vae_path, map_location=_device)
    decoder_state_dict = {}
    for key, value in vae_state_dict.items():
        if "decoder." in key or "conv2" in key:
            decoder_state_dict[key] = value

    del vae_state_dict
    gc.collect()

    vae_encoder.eval()
    vae_encoder.to(dtype=torch.float16)
    vae_encoder.requires_grad_(False)
    vae_encoder.to(_device)

    keys = vae_decoder.load_state_dict(decoder_state_dict, strict=False)
    del decoder_state_dict
    gc.collect()
    print(f"Incompatible {keys} while loading vae decoder")

    vae_decoder.eval()
    vae_decoder.to(dtype=torch.float16)
    vae_decoder.requires_grad_(False)
    vae_decoder.to(_device)

    t_finish = time.time()
    print(f"VAE load completed in: {t_finish - t_start:.2f}s")
    return vae_encoder, vae_decoder
