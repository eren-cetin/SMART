"""What every Wan-style DiT here shares: timestep embedding, per-token head, (un)patchify, I2V conditioning.

The models keep their own constructors and forwards; they must define ``patch_embedding``,
``time_embedding``, ``time_projection``, ``head``, the ``freqs_cos`` / ``freqs_sin`` buffers and the
geometry attributes (``dim``, ``freq_dim``, ``patch_size``, ``patch_grid``, ``latent_ch``, ``mask_ch``).
The parameter names are load-bearing: the pretraining graft and the Lyra export key on them.
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import Tensor, nn
from wan.modules.model import sinusoidal_embedding_1d


class DiTBase(nn.Module):
    """Helpers shared by the bidirectional, causal and memory-conditioned DiTs."""

    freqs_cos: Tensor
    freqs_sin: Tensor

    @property
    def freqs(self) -> tuple[Tensor, Tensor]:
        """The ``(freqs_cos, freqs_sin)`` RoPE buffers consumed by every block."""
        return self.freqs_cos, self.freqs_sin

    def embed_timesteps(self, t: Tensor) -> tuple[Tensor, Tensor]:
        """Map per-token diffusion timesteps to Wan ``(e_time, e_mod)`` embeddings.

        Args:
            t: ``(B, N_axis)`` per-token timesteps.

        Returns:
            ``(e_time, e_mod)`` shaped ``(B, N_axis, dim)`` and ``(B, N_axis, 6, dim)``, both fp32.
        """
        B, N = t.shape
        with torch.autocast(device_type=t.device.type, dtype=torch.float32):
            t_flat = t.reshape(B * N).float() * 1000.0
            e_time_flat = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t_flat).float())
            e_time = e_time_flat.reshape(B, N, self.dim)
            e_mod = self.time_projection(e_time).unflatten(-1, (6, self.dim))

        return e_time, e_mod

    def _head_forward(self, x: Tensor, e_time: Tensor) -> Tensor:
        """Apply the Wan ``Head`` with per-token ``e_time`` conditioning.

        Args:
            x: ``(B, S, dim)`` residual stream entering the head.
            e_time: ``(B, S, dim)`` fp32 per-token time embedding.

        Returns:
            ``(B, S, latent_ch * prod(patch_size))`` head tokens.
        """
        assert e_time.dtype == torch.float32
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, dtype=torch.float32):
            e_chunks = (self.head.modulation + e_time.unsqueeze(2)).chunk(2, dim=2)
            e_shift = e_chunks[0].squeeze(2)
            e_scale = e_chunks[1].squeeze(2)
            modulated = self.head.norm(x).float() * (1 + e_scale) + e_shift

        return self.head.head(modulated.to(dtype))

    def _unpatchify(self, tokens: Tensor, n_q: int) -> Tensor:
        """Unpatchify head tokens ``(B, n_q*ppf, D)`` to latents ``(B, n_q, C, H, W)``."""
        ph_t, ph_h, ph_w = self.patch_size
        return rearrange(
            tokens,
            "b (tq hp wp) (c pt ph pw) -> b (tq pt) c (hp ph) (wp pw)",
            tq=n_q,
            hp=self.patch_grid[0],
            wp=self.patch_grid[1],
            c=self.latent_ch,
            pt=ph_t,
            ph=ph_h,
            pw=ph_w,
        )

    def _patch_embed(self, lat: Tensor) -> Tensor:
        """Patch-embed a stack ``(B, n, in_ch, H, W)`` to tokens ``(B, n*ppf, dim)``."""
        x = rearrange(lat, "b t c h w -> b c t h w")
        return rearrange(self.patch_embedding(x), "b d t h w -> b (t h w) d")

    def _build_cond(self, latents: Tensor) -> Tensor:
        """Build the Wan2.1-I2V conditioning block ``(B, T, 20, H, W)`` = ``[mask(4) | cond(16)]``.

        Mask: Wan's ``image2video.py`` construction (ones on the first pixel frame, repeated ``mask_ch``
        times so the causal fold lands it in latent frame 0, then folded), i.e. 1 on latent frame 0 and 0
        elsewhere at the 4:1 fold. Cond: ``latents[:, 0]`` at frame 0 and zeros elsewhere, the latent-space
        analogue of Wan's ``VAE.encode([frame0, zeros...])`` and exact on frame 0, where the information is.
        """
        B, T = latents.shape[:2]
        H, W = latents.shape[-2:]
        f = self.mask_ch  # temporal fold: latent 0 owns pixel 0, latent k>=1 owns pixels [4k-3, 4k]
        T_pix = f * (T - 1) + 1

        msk = latents.new_zeros(B, T_pix, H, W)
        msk[:, 0] = 1.0
        msk = torch.cat([msk[:, 0:1].repeat(1, f - 1, 1, 1), msk], dim=1)  # -> f*T frames
        mask = rearrange(msk, "b (t f) h w -> b t f h w", f=f)  # (B, T, 4, H, W)

        cond = torch.zeros_like(latents)
        cond[:, 0] = latents[:, 0]

        return torch.cat([mask, cond], dim=2)  # (B, T, 20, H, W)

    def _noise_context(self, ctx_lat: Tensor) -> tuple[Tensor, Tensor | None]:
        """Apply train-time context-noise augmentation and return ``(ctx_lat, t_ctx_frame)``.

        Noises a per-frame subset of the context so the model tolerates the imperfect
        (self-generated) history it meets at rollout. The applied level is returned so the caller
        can set it on those tokens' timestep axis. No-op outside training or when disabled.
        """
        if not (self.training and self.ctx_noise and ctx_lat.shape[1] > 0):
            return ctx_lat, None

        B, n = ctx_lat.shape[:2]
        device = ctx_lat.device
        clip_on = torch.rand(B, device=device) < self.ctx_p_clip
        frame_on = (torch.rand(B, n, device=device) < self.ctx_p_frame) & clip_on[:, None]
        t_ctx_frame = torch.rand(B, n, device=device) * self.ctx_t_max * frame_on
        t_b = t_ctx_frame[..., None, None, None].to(ctx_lat.dtype)
        return (1.0 - t_b) * ctx_lat + t_b * torch.randn_like(ctx_lat), t_ctx_frame
