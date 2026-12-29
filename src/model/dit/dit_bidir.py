"""Bidirectional DiT (``DiTBidir``): the pretraining model, no memory.

A plain I2V video diffusion model: one forward builds ``[ SINK | GENERATION ]``, attends all-to-all over
it and returns a flow-matching v-prediction on the GENERATION frames ``[1, T)``, which share one noise
level. Positional encoding is temporal + 2D spatial RoPE, no camera PRoPE.

These weights are grafted into the memory-conditioned DiT (``src/utils/graft_dit_into_full.py``), so
the parameter names and shapes are load-bearing: the state dict must match ``MemoryDiT``'s non-``ssm.``
parameters and map onto ``Lyra2WanModel`` under a rename
(``src/utils/export_dit_to_lyra.py``).
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from wan.modules.model import Head

from src.model.chunkwise_attn.bidir_geometry import build_bidir_blockmask, build_bidir_token_index
from src.model.chunkwise_attn.block_without_prope import ChunkDiTBlockWithoutPRoPE
from src.model.dit.dit_base import DiTBase
from src.model.embeddings.rope import build_freqs


class DiTBidir(DiTBase):
    """Bidirectional I2V DiT over ``[ SINK | GENERATION ]``, with no camera PRoPE.

    Frame 0 is the clean condition (SINK, ``t = 0``); frames ``[1, T)`` are noised at one shared level and
    attend to everything. The model is invariant to the poses: pretraining learns an appearance and
    dynamics prior, and the memory-conditioned DiT turns camera PRoPE on. At ``head_dim=128`` only head
    channels ``[24, 44)`` change meaning between the two (temporal RoPE here, camera PRoPE there).

    Conditioning follows Wan2.1-I2V / Lyra2.0: the SINK token (Lyra's anchor frame) plus 20 input channels
    ``[mask(4) | cond(16)]``, ``in_ch = 36`` (:meth:`_build_cond`). The channels add nothing to the anchor
    here; they pretrain the interface Lyra's depth-warp render uses.

    Args:
        cfg: Hydra config. Reads the latent shape and the backbone keys of ``cfg.model``; the camera and
            chunk-causal keys are ignored, so the model composes the same ``memory_dit.yaml`` backbone
            block as ``MemoryDiT``.

    Attributes:
        patch_embedding: Conv3d patch embed shared by both token streams.
        time_embedding: Wan timestep MLP.
        time_projection: Wan timestep-to-modulation MLP (``6 * dim``).
        blocks: The ``num_layers`` :class:`ChunkDiTBlockWithoutPRoPE` layers.
        head: Wan ``Head`` projecting GENERATION tokens to latent patches.
        gradient_checkpointing: When True, each block runs under ``torch.utils.checkpoint``.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model

        self.latent_ch = int(mcfg.latent_ch)
        self.latent_h = int(mcfg.latent_h)
        self.latent_w = int(mcfg.latent_w)
        self.patch_size = tuple(int(p) for p in mcfg.get("patch_size", (1, 2, 2)))
        ph_t, ph_h, ph_w = self.patch_size
        assert ph_t == 1, f"temporal patching (ph_t > 1) not supported; got {self.patch_size}"
        assert self.latent_h % ph_h == 0 and self.latent_w % ph_w == 0, (
            f"latent grid ({self.latent_h}, {self.latent_w}) must divide patch ({ph_h}, {ph_w})"
        )
        self.patch_grid = (self.latent_h // ph_h, self.latent_w // ph_w)
        self.ppf = self.patch_grid[0] * self.patch_grid[1]
        self.grid_w = self.patch_grid[1]

        self.dim = int(mcfg.dim)
        self.num_heads = int(mcfg.num_heads)
        assert self.dim % self.num_heads == 0

        self.head_dim = self.dim // self.num_heads
        self.num_layers = int(mcfg.num_layers)
        self.ffn_dim = int(mcfg.get("ffn_dim", 4 * self.dim))
        self.norm_eps = float(mcfg.get("norm_eps", 1e-6))
        self.freq_dim = int(mcfg.get("freq_dim", 256))
        self.sink_self_attend = bool(mcfg.get("sink_self_attend", False))

        # [ latent(16) | mask(4) | cond(16) ] = 36, the Wan I2V input layout, so the Lyra export is a pure
        # reshape. mask_ch = 4 is the Wan VAE's temporal fold, not a free parameter.
        self.mask_ch = 4
        self.cond_ch = self.mask_ch + self.latent_ch
        self.in_ch = self.latent_ch + self.cond_ch

        self.patch_embedding = nn.Conv3d(
            self.in_ch, self.dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, self.dim * 6))

        self.blocks = nn.ModuleList(
            [
                ChunkDiTBlockWithoutPRoPE(
                    self.dim, self.num_heads, self.ffn_dim, patches_per_frame=self.ppf, norm_eps=self.norm_eps
                )
                for _ in range(self.num_layers)
            ]
        )

        self.head = Head(self.dim, self.latent_ch, self.patch_size, eps=self.norm_eps)

        freqs_cos, freqs_sin = build_freqs(self.head_dim)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        self.gradient_checkpointing = False

    def forward(self, latents: Tensor, c2w: Tensor, K: Tensor, noisy_gen: Tensor, t_gen: Tensor) -> Tensor:
        """Run one bidirectional forward over ``[ sink | generation ]``.

        Args:
            latents: ``(B, T, C, H, W)`` clean latents; only frame 0 (the SINK) is read.
            c2w: Unused; kept for call-shape parity with the camera-conditioned DiTs.
            K: Unused, as ``c2w``.
            noisy_gen: ``(B, T-1, C, H, W)`` noised generation frames ``[1, T)``.
            t_gen: ``(B, 1)`` diffusion timestep shared by every generation frame.

        Returns:
            ``(B, T-1, C, H, W)`` velocity prediction ``v = noise - x0`` on the generation frames.
        """
        B, T = latents.shape[:2]
        device = latents.device
        T_gen = T - 1
        assert noisy_gen.shape[1] == T_gen, (
            f"noisy_gen must cover gen frames [1, T) = {T_gen}; got {noisy_gen.shape[1]}"
        )
        assert t_gen.shape[1] == 1, (
            f"bidirectional training uses ONE noise level per clip; got t_gen {tuple(t_gen.shape)}"
        )

        # The SINK gets frame 0's cond block (mask=1, cond=frame 0), each GEN frame mask=0, cond=0.
        cond = self._build_cond(latents)
        x_sink = self._patch_embed(torch.cat([latents[:, 0:1], cond[:, 0:1]], dim=2))
        x_gen = self._patch_embed(torch.cat([noisy_gen, cond[:, 1:]], dim=2))
        x = torch.cat([x_sink, x_gen], dim=1)

        idx = build_bidir_token_index(T, self.ppf, self.grid_w, device)

        off_gen = x_sink.shape[1]
        block_mask = build_bidir_blockmask(x.shape[1], off_gen, device, self.sink_self_attend)

        # t = 0 on the clean SINK, the shared t_gen on every GEN token.
        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=t_gen.dtype)
        t_tok[:, off_gen:] = t_gen[:, 0:1]
        e_time, e_mod = self.embed_timesteps(t_tok)

        t_idx_per_token = idx.t_idx[None].expand(B, x.shape[1])
        for block in self.blocks:
            block_args = (x, e_mod, self.freqs, t_idx_per_token, idx.h_pos, idx.w_pos, block_mask)

            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, *block_args, use_reentrant=False)
            else:
                x = block(*block_args)

        tokens = self._head_forward(x[:, off_gen:], e_time[:, off_gen:])
        return self._unpatchify(tokens, n_q=T_gen)
