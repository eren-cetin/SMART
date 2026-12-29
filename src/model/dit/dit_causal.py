"""Full-history chunk-causal DiT (``DiTCausal``): teacher-forced, attention-only, no memory.

Keeps the ``[ SINK | CONTEXT | GENERATION ]`` layout but lets a generation chunk attend to every earlier
frame::

    sink    : always                 (frame 0, the clean anchor)
    context : 1 <= f_k < s_q         (all clean history below the chunk start)
    gen     : t_k == t_q             (bidirectional within the chunk)

The clean rows run ACDiT's SCAM (``clean_stream="block_causal"``): a context token reads the sink, its
own clean chunk and every earlier one. This is valid because the context is a prefix.

The mask builders are the shared ones, called with ``W = T`` (any ``W >= T`` makes the window's lower
bound vacuous) unless ``window_w`` is set, which bounds the context window.

Parameters are exactly :class:`~src.model.dit.dit_bidir.DiTBidir`'s, so a pretraining checkpoint
strict-loads.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from wan.modules.model import Head

from src.data.frames import infer_fold
from src.model.chunkwise_attn.block_with_prope import ChunkDiTBlockWithPRoPE
from src.model.chunkwise_attn.geometry import (
    _assemble_token_index,
    build_chunk_token_index,
    build_token_cams,
    build_token_index,
)
from src.model.chunkwise_attn.kv_cache import CleanKVCache, cached_block, clean_row_mask
from src.model.chunkwise_attn.mask import build_chunk_blockmask
from src.model.dit.dit_base import DiTBase
from src.model.embeddings.rope import build_freqs

# ACDiT's SCAM clean stream; valid only because the context is a prefix.
CLEAN_STREAM = "block_causal"


class DiTCausal(DiTBase):
    """Chunk-causal I2V DiT over ``[ SINK | CONTEXT | GENERATION ]`` with the full clean history.

    Frame 0 is the clean condition (SINK), frames ``[1, T-N)`` the clean teacher-forced CONTEXT stream and
    frames ``[1, T)`` the noised GENERATION stream, one diffusion level per ``chunk_n``-frame chunk.
    Chunk ``t`` attends to the sink, every context frame below its start ``s = 1 + t*N`` and its own
    generation tokens. Clean rows attend the clean stream block-causally and never see a GEN key.

    Positional encoding is temporal + 2D spatial RoPE plus frame-0-anchored camera PRoPE. Conditioning
    is Wan2.1-I2V's ``[ latent(16) | mask(4) | cond(16) ]``: known frames carry ``mask = 1`` and their
    own latent, generation frames ``mask = 0`` and ``cond = 0`` (there is no draft).

    Args:
        cfg: Hydra config. Reads the latent shape, the backbone keys, the camera keys, ``chunk_n``,
            ``ctx_noise`` and ``window_w`` (null = full history) of ``cfg.model``; the memory keys of
            the shared ``memory_dit`` group are ignored.

    Attributes:
        patch_embedding: Conv3d patch embed shared by all three token streams.
        time_embedding: Wan timestep MLP.
        time_projection: Wan timestep-to-modulation MLP (``6 * dim``).
        blocks: The ``num_layers`` :class:`ChunkDiTBlockWithPRoPE` layers.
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
        self.rerope_last_k_temporal = int(mcfg.get("rerope_last_k_temporal", 20))

        self.chunk_n = int(mcfg.get("chunk_n", 4))
        self.trans_scale = float(mcfg.get("trans_scale", 1.0))

        # Context-noise augmentation (train time): noise some CONTEXT frames and set their true t, to
        # narrow the teacher-forced / autoregressive gap.
        cn = mcfg.get("ctx_noise", None)
        self.ctx_noise = bool(cn.get("enabled", False)) if cn is not None else False
        if self.ctx_noise:
            self.ctx_p_clip = float(cn.get("p_clip", 0.5))  # prob a clip's context is augmented
            self.ctx_p_frame = float(cn.get("p_frame", 0.5))  # per-frame prob within an augmented clip
            self.ctx_t_max = float(cn.get("t_max", 0.3))  # noise level ~ U(0, t_max]

        # [ latent(16) | mask(4) | cond(16) ] = 36, as DiTBidir, so the pretraining warm start is a pure copy.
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

        self.head = Head(self.dim, self.latent_ch, self.patch_size, eps=self.norm_eps)

        freqs_cos, freqs_sin = build_freqs(self.head_dim)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        self.gradient_checkpointing = False

        # Clean context window in latent frames; null / 0 = full history. The causal configs override the
        # shared `window_w: 6` (src/tasks/eval_maze_causal.py may also set it after build). Honoured by
        # forward() and generate_chunk; the cached path refuses it, since a cached clean key aggregates
        # every earlier clean chunk.
        wv = mcfg.get("window_w", None)
        self.window_w: int | None = int(wv) if wv else None

    def _with_cond(self, lat: Tensor, cond: Tensor | None, known: float) -> Tensor:
        """Assemble one stream's ``[ latent(16) | mask(4) | cond(16) ]`` block (Wan2.1-I2V order).

        Args:
            lat: ``(B, n, latent_ch, H, W)`` the stream's latents, clean or noised.
            cond: ``(B, n, latent_ch, H, W)`` conditioning content, or ``None`` for zeros. Known streams
                pass their own latent, the generation stream ``None``.
            known: 1.0 on clean known frames, 0.0 on generated ones; fills the mask channels.

        Returns:
            ``(B, n, in_ch, H, W)``.
        """
        mask = lat.new_full((lat.shape[0], lat.shape[1], self.mask_ch, *lat.shape[-2:]), float(known))
        cond = torch.zeros_like(lat) if cond is None else cond.to(lat.dtype)
        return torch.cat([lat, mask, cond], dim=2)

    def forward(self, latents: Tensor, c2w: Tensor, K: Tensor, noisy_gen: Tensor, t_gen: Tensor) -> Tensor:
        """Run one whole-clip forward over ``[ sink | context | generation ]``.

        Args:
            latents: ``(B, T, C, H, W)`` clean latents (the sink and the teacher-forced context).
            c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world, pixel rate; folded to the latent
                frames here.
            K: ``(B, PT, 3, 3)`` intrinsics, pixel rate.
            noisy_gen: ``(B, T-1, C, H, W)`` noised generation frames ``[1, T)``.
            t_gen: ``(B, C_chunks)`` diffusion timestep per ``chunk_n``-frame chunk.

        Returns:
            ``(B, T-1, C, H, W)`` velocity prediction ``v = noise - x0`` on the generation frames.
        """
        B, T = latents.shape[:2]
        N = self.chunk_n
        W = min(int(self.window_w), T) if self.window_w else T
        device = latents.device
        T_gen = T - 1
        T_ctx = T - N
        assert noisy_gen.shape[1] == T_gen, (
            f"noisy_gen must cover gen frames [1, T) = {T_gen}; got {noisy_gen.shape[1]}"
        )

        # CONTEXT starts at frame 1 (frame 0 is the SINK's). Known frames carry mask = 1 and their own
        # latent, GEN frames mask = 0 and cond = 0.
        x_sink = self._patch_embed(self._with_cond(latents[:, 0:1], latents[:, 0:1], 1.0))

        ctx_lat, t_ctx_frame = self._noise_context(latents[:, 1:T_ctx])
        x_ctx = self._patch_embed(self._with_cond(ctx_lat, ctx_lat, 1.0))
        x_gen = self._patch_embed(self._with_cond(noisy_gen, None, 0.0))
        x = torch.cat([x_sink, x_ctx, x_gen], dim=1)

        # Fold the pixel-rate trajectory to the latent frames (the encoder's causal owners), then lift it.
        f = infer_fold(c2w.shape[1], T)
        c2w_lat, K_lat = c2w[:, ::f][:, :T], K[:, ::f][:, :T]
        idx = build_token_index(T, N, W, self.ppf, self.grid_w, device, use_coarse=False)
        P, P_inv = build_token_cams(c2w_lat.float(), K_lat.float(), idx, self.ppf, self.trans_scale)
        P = P.to(x.dtype)
        P_inv = P_inv.to(x.dtype)

        block_mask = build_chunk_blockmask(idx, N, W, device, self.sink_self_attend, CLEAN_STREAM)

        # t = 0 on SINK/CONTEXT (or the true level on augmented context frames), t_gen[:, chunk] on GEN.
        off_gen = x_sink.shape[1] + x_ctx.shape[1]
        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=t_gen.dtype)
        gen_chunk = idx.chunk[off_gen:]
        t_tok[:, off_gen:] = t_gen.gather(1, gen_chunk[None].expand(B, -1))

        if t_ctx_frame is not None:
            t_tok[:, x_sink.shape[1] : off_gen] = t_ctx_frame.repeat_interleave(self.ppf, dim=1).to(
                t_tok.dtype
            )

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

    @torch.no_grad()
    def generate_chunk(
        self,
        mem: Tensor,
        noisy_chunk: Tensor,
        c2w: Tensor,
        K: Tensor,
        t_chunk: Tensor,
        s: int,
        t_ctx: Tensor | None = None,
    ) -> Tensor:
        """Run the compact single-chunk forward of one Euler step of the rollout.

        Builds only what the chunk may attend to, ``[ SINK | CONTEXT([1, s)) | GEN(chunk) ]``, with the
        same geometry and mask producers as :meth:`forward`, so the velocity matches the whole-clip one.

        Args:
            mem: ``(B, >= s, C, H, W)`` committed history (clean latents or the model's own generations).
            noisy_chunk: ``(B, n_read, C, H, W)`` current noised generation frames.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
            K: ``(B, T, 3, 3)`` intrinsics, latent rate.
            t_chunk: ``(B,)`` diffusion timestep of this chunk's GEN tokens.
            s: Chunk start frame (``1 + t * N``).
            t_ctx: ``(B, ctx_hi - ctx_lo)`` per-context-frame noise stamps (0 for clean frames, the
                residual level for generated ones), or ``None``. The content is not re-noised.

        Returns:
            ``(B, n_read, C, H, W)`` velocity prediction for frames ``[s, s + n_read)``.
        """
        B = mem.shape[0]
        device = mem.device
        T = c2w.shape[1]
        N = self.chunk_n
        W = min(int(self.window_w), T) if self.window_w else T
        n_read = noisy_chunk.shape[1]
        f_hi = s + n_read
        ctx_lo, ctx_hi = max(1, s - W), min(s, T - N)  # capped like the whole-clip stream

        x_sink = self._patch_embed(self._with_cond(mem[:, 0:1], mem[:, 0:1], 1.0))
        if ctx_hi > ctx_lo:
            ctx = mem[:, ctx_lo:ctx_hi]
            x_ctx = self._patch_embed(self._with_cond(ctx, ctx, 1.0))
        else:  # chunk 0: sink-only clean context
            x_ctx = x_sink.new_zeros(B, 0, self.dim)

        x_gen = self._patch_embed(self._with_cond(noisy_chunk, None, 0.0))
        x = torch.cat([x_sink, x_ctx, x_gen], dim=1)

        idx = build_chunk_token_index(s, f_hi, W, N, T, self.ppf, self.grid_w, device, use_coarse=False)
        P, P_inv = build_token_cams(c2w.float(), K.float(), idx, self.ppf, self.trans_scale)
        P = P.to(x.dtype)
        P_inv = P_inv.to(x.dtype)
        block_mask = build_chunk_blockmask(idx, N, W, device, self.sink_self_attend, CLEAN_STREAM)

        off_gen = x_sink.shape[1] + x_ctx.shape[1]
        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=t_chunk.dtype)
        t_tok[:, off_gen:] = t_chunk[:, None]

        if t_ctx is not None and x_ctx.shape[1] > 0:
            t_tok[:, x_sink.shape[1] : off_gen] = t_ctx.repeat_interleave(self.ppf, dim=1).to(t_tok.dtype)

        e_time, e_mod = self.embed_timesteps(t_tok)

        t_idx_per_token = idx.t_idx[None].expand(B, x.shape[1])
        for block in self.blocks:
            x = block(x, e_mod, (P, P_inv), self.freqs, t_idx_per_token, idx.h_pos, idx.w_pos, block_mask)

        tokens = self._head_forward(x[:, off_gen:], e_time[:, off_gen:])
        return self._unpatchify(tokens, n_q=n_read)

    # Cached rollout: the outputs of generate_chunk in O(T) instead of O(T^2) (chunkwise_attn/kv_cache.py).

    @torch.no_grad()
    def extend_clean_cache(
        self,
        cache: CleanKVCache,
        mem: Tensor,
        upto: int,
        c2w: Tensor,
        K: Tensor,
        t_ctx_value: float | None = None,
    ) -> None:
        """Compute the clean frames ``[cache.n_frames, upto)`` once and append them to ``cache``.

        Frame 0 is the SINK and ``[1, upto)`` the CONTEXT, so ``upto`` is the ``min(s, T - N)`` cap of
        :meth:`generate_chunk`. Exact under the block-causal clean stream: a clean frame reads only
        frames at or below its own chunk.

        Args:
            cache: The cache to extend in place.
            mem: ``(B, >= upto, C, H, W)`` committed history.
            upto: Exclusive end frame; no-op when ``upto <= cache.n_frames``.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
            K: ``(B, T, 3, 3)`` intrinsics, latent rate.
            t_ctx_value: Context timestep stamp, or ``None`` for clean ``t = 0``. Must stay constant
                across calls (a cached key bakes it in).
        """
        assert self.window_w is None, (
            "window_w is set but the CACHED path is exact only for the full history: a cached "
            "clean key aggregates every earlier clean chunk under SCAM, so windowing only the "
            "gen->ctx edges still reaches the whole past through those keys. Use generate_chunk."
        )
        cache.assert_stamp(t_ctx_value)
        lo, hi = cache.n_frames, int(upto)
        if hi <= lo:
            return

        B = mem.shape[0]
        device = mem.device
        N, W = self.chunk_n, c2w.shape[1]  # W = T: the clean reach is the whole prefix

        # A clean chunk is appended whole: its frames attend each other both ways.
        assert lo == 0 or (lo - 1) % N == 0, (
            f"cache must extend on a clean-chunk boundary (1 + k*{N}); got lo={lo}"
        )

        # Only this block's rows of the clean-stream rule: the full (S, S) square is O(T^2).
        idx = _assemble_token_index(
            [0], list(range(1, hi)), [], N, self.ppf, self.grid_w, device, use_coarse=False
        )
        allow = clean_row_mask(
            idx.group, idx.frame, lo * self.ppf, hi * self.ppf, N, W, self.sink_self_attend, CLEAN_STREAM
        )
        new = slice(lo * self.ppf, hi * self.ppf)

        lat = mem[:, lo:hi]
        x = self._patch_embed(self._with_cond(lat, lat, 1.0))

        P, P_inv = build_token_cams(c2w.float(), K.float(), idx, self.ppf, self.trans_scale)
        cam = (P[:, new].to(x.dtype), P_inv[:, new].to(x.dtype))

        # The SINK stays at t = 0; CONTEXT frames carry the stamp when one is given.
        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=torch.float32)
        if t_ctx_value is not None:
            t_tok[:, :] = float(t_ctx_value)
            if lo == 0:
                t_tok[:, : self.ppf] = 0.0

        _, e_mod = self.embed_timesteps(t_tok)
        t_idx = idx.t_idx[new][None].expand(B, -1)

        for i, block in enumerate(self.blocks):
            x, k, v = cached_block(
                block,
                x,
                e_mod,
                cam,
                self.freqs,
                t_idx,
                idx.h_pos[new],
                idx.w_pos[new],
                k_prev=cache.k[i] if i < len(cache.k) else None,
                v_prev=cache.v[i] if i < len(cache.v) else None,
                mask=allow,
            )
            cache.append(i, k, v)

        cache.n_frames = hi

    @torch.no_grad()
    def generate_chunk_cached(
        self,
        cache: CleanKVCache,
        noisy_chunk: Tensor,
        c2w: Tensor,
        K: Tensor,
        t_chunk: Tensor,
        s: int,
    ) -> Tensor:
        """Predict the velocity of chunk ``s`` for one Euler step, reading the clean prefix from ``cache``.

        Returns what :meth:`generate_chunk` returns but runs only the chunk's own
        tokens through the blocks. Attention is dense: every cached clean key lies below the chunk
        start, so every generation query may read all of them plus its own chunk (asserted below).

        Args:
            cache: Clean prefix cache, extended to ``min(s, T - N)`` frames.
            noisy_chunk: ``(B, n_read, C, H, W)`` current noised generation frames.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
            K: ``(B, T, 3, 3)`` intrinsics, latent rate.
            t_chunk: ``(B,)`` diffusion timestep of this chunk's GEN tokens.
            s: Chunk start frame (``1 + t * N``).

        Returns:
            ``(B, n_read, C, H, W)`` velocity prediction for frames ``[s, s + n_read)``.
        """
        B = noisy_chunk.shape[0]
        device = noisy_chunk.device
        T = c2w.shape[1]
        N = self.chunk_n
        n_read = noisy_chunk.shape[1]
        f_hi = s + n_read

        assert self.window_w is None, (
            "window_w is set but the CACHED path is exact only for the full history: a cached "
            "clean key aggregates every earlier clean chunk under SCAM, so windowing only the "
            "gen->ctx edges still reaches the whole past through those keys. Use generate_chunk."
        )

        assert cache.n_frames == min(s, T - N), (
            f"cache holds {cache.n_frames} clean frames but chunk s={s} reads {min(s, T - N)}; "
            "call extend_clean_cache before generating this chunk"
        )

        idx = _assemble_token_index(
            [], [], list(range(s, f_hi)), N, self.ppf, self.grid_w, device, use_coarse=False
        )

        # Dense-path precondition: every GEN row of chunk_allow_mask is all-True.
        assert int(idx.chunk.unique().numel()) == 1, (
            f"cached decode needs one chunk per call, so every GEN row sees every key; frames "
            f"[{s}, {f_hi}) span chunks {idx.chunk.unique().tolist()}"
        )

        x = self._patch_embed(self._with_cond(noisy_chunk, None, 0.0))
        P, P_inv = build_token_cams(c2w.float(), K.float(), idx, self.ppf, self.trans_scale)
        cam = (P.to(x.dtype), P_inv.to(x.dtype))

        t_tok = t_chunk[:, None].expand(B, x.shape[1]).to(torch.float32)
        e_time, e_mod = self.embed_timesteps(t_tok)
        t_idx = idx.t_idx[None].expand(B, -1)

        for i, block in enumerate(self.blocks):
            x, _, _ = cached_block(
                block,
                x,
                e_mod,
                cam,
                self.freqs,
                t_idx,
                idx.h_pos,
                idx.w_pos,
                k_prev=cache.k[i],
                v_prev=cache.v[i],
                mask=None,
            )

        tokens = self._head_forward(x, e_time)
        return self._unpatchify(tokens, n_q=n_read)
