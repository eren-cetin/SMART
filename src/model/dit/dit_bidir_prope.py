"""Bidirectional pretraining DiT with camera PRoPE (``DiTBidirPRoPE``).

:class:`~src.model.dit.dit_bidir.DiTBidir` is camera-blind, so its rollouts do not follow the trajectory.
This variant swaps in :class:`ChunkDiTBlockWithPRoPE` and lifts the trajectory into per-token
projections; everything else is inherited, so the two models differ only in whether the pose reaches
attention.

Warning:
    The state dict has ``DiTBidir``'s keys and shapes but a different RoPE channel split (head channels
    ``[24, 44)`` change meaning), so a checkpoint of one model loads into the other and is silently
    misread. Train this model from scratch.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from src.data.frames import infer_fold
from src.model.chunkwise_attn.bidir_geometry import build_bidir_blockmask, build_bidir_token_index
from src.model.chunkwise_attn.block_with_prope import ChunkDiTBlockWithPRoPE
from src.model.chunkwise_attn.geometry import build_token_cams
from src.model.dit.dit_bidir import DiTBidir


class DiTBidirPRoPE(DiTBidir):
    """:class:`DiTBidir` with camera PRoPE in every block.

    Args:
        cfg: Hydra config. Reads what :class:`DiTBidir` reads, plus ``rerope_last_k_temporal`` and
            ``trans_scale``.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        mcfg = cfg.model
        self.rerope_last_k_temporal = int(mcfg.get("rerope_last_k_temporal", 20))
        self.trans_scale = float(mcfg.get("trans_scale", 1.0))
        # Rebuilt after the PRoPE-free stack, which the init RNG order of the paper checkpoints includes.
        self.blocks = nn.ModuleList(
            [
                ChunkDiTBlockWithPRoPE(
                    self.dim,
                    self.num_heads,
                    self.ffn_dim,
                    patches_per_frame=self.ppf,
                    norm_eps=self.norm_eps,
                    rerope_last_k_temporal=self.rerope_last_k_temporal,
                )
                for _ in range(self.num_layers)
            ]
        )

    def forward(self, latents: Tensor, c2w: Tensor, K: Tensor, noisy_gen: Tensor, t_gen: Tensor) -> Tensor:
        """Run one camera-conditioned bidirectional forward over ``[ sink | generation ]``.

        Args:
            latents: ``(B, T, C, H, W)`` clean latents; only frame 0 (the SINK) is read.
            c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world, pixel rate; folded to the latent
                frames here.
            K: ``(B, PT, 3, 3)`` intrinsics, pixel rate.
            noisy_gen: ``(B, T-1, C, H, W)`` noised generation frames ``[1, T)``.
            t_gen: ``(B, 1)`` diffusion timestep shared by every generation frame.

        Returns:
            ``(B, T-1, C, H, W)`` velocity prediction on the generation frames.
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

        # As DiTBidir.forward, plus the camera lift.
        cond = self._build_cond(latents)
        x_sink = self._patch_embed(torch.cat([latents[:, 0:1], cond[:, 0:1]], dim=2))
        x_gen = self._patch_embed(torch.cat([noisy_gen, cond[:, 1:]], dim=2))
        x = torch.cat([x_sink, x_gen], dim=1)

        idx = build_bidir_token_index(T, self.ppf, self.grid_w, device)
        off_gen = x_sink.shape[1]
        block_mask = build_bidir_blockmask(x.shape[1], off_gen, device, self.sink_self_attend)

        # Fold the pixel-rate trajectory to the latent frames (the encoder's causal owners), then lift it.
        f = infer_fold(c2w.shape[1], T)
        c2w_lat, K_lat = c2w[:, ::f][:, :T], K[:, ::f][:, :T]
        P, P_inv = build_token_cams(c2w_lat.float(), K_lat.float(), idx, self.ppf, self.trans_scale)
        P = P.to(x.dtype)
        P_inv = P_inv.to(x.dtype)

        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=t_gen.dtype)
        t_tok[:, off_gen:] = t_gen[:, 0:1]
        e_time, e_mod = self.embed_timesteps(t_tok)

        t_idx_per_token = idx.t_idx[None].expand(B, x.shape[1])
        for block in self.blocks:
            block_args = (x, e_mod, (P, P_inv), self.freqs, t_idx_per_token, idx.h_pos, idx.w_pos, block_mask)

            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, *block_args, use_reentrant=False)
            else:
                x = block(*block_args)

        tokens = self._head_forward(x[:, off_gen:], e_time[:, off_gen:])
        return self._unpatchify(tokens, n_q=T_gen)
