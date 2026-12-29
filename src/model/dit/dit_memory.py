"""Chunkwise-diffusion DiT (``MemoryDiT``): memory drafts as Wan2.1-I2V conditioning channels.

The memory's draft of each frame (the "coarse" latents) rides the conditioning channels. The layout is
``[ SINK | CONTEXT | GENERATION ]`` and every token carries 36 input channels::

    [ latent(16) | mask(4) | cond(16) ]

This is Wan2.1-I2V's input, and how Lyra 2.0 conditions (its ``cond`` is a depth-warp render; here it is
the memory's draft). The mask channels carry trust: 1 on clean known frames, ``1 - tau_c`` on generation
frames under ``conf_cond`` (all-ones when disabled).

The draft is positionally aligned with its target, and the non-``ssm.`` key set is exactly
``DiTBidir``'s, so the pretraining graft (``src/utils/graft_dit_into_full.py``) is a pure copy.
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
from src.model.dit.memory_cond import DraftChannels
from src.model.embeddings.rope import build_freqs
from src.model.memory import get_memory_arch
from src.model.memory.frozen import resolve_conf_calibration, resolve_memory_cfg
from src.model.memory.slot.slot_memory import SlotMemory


class MemoryDiT(DraftChannels, DiTBase):
    """Frozen slot memory drafting each frame (as I2V channels) plus a Wan-style sharpening DiT.

    One sequence ``[ SINK | CONTEXT | GENERATION ]`` per forward; only GENERATION rows are loss-bearing.
    PRoPE is frame-0 anchored; the per-chunk diffusion timestep modulates the GENERATION tokens, clean
    tokens carry ``t = 0``. ``cond`` is the memory's draft of the frame (the clean latent itself on
    SINK/CONTEXT) and ``mask`` the per-cell trust in it.

    Args:
        cfg: Hydra config. Reads the latent shape, the backbone keys, the camera keys and the chunk
            geometry (``chunk_n``, ``window_w``) of ``cfg.model``; the memory config comes from
            ``resolve_memory_cfg``. ``cfg.train.freeze_memory`` (default True) selects a frozen memory with
            no-grad drafts over a finetuned one.

    Attributes:
        ssm: The frozen or finetuned memory model.
        patch_embedding: Conv3d patch embed (36 in-channels) shared by all three token streams.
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

        ssm_cfg = resolve_memory_cfg(mcfg)
        # The draft readers follow the memory's `arch`. Plain functions, not modules: no state_dict keys.
        mem = get_memory_arch(ssm_cfg)
        assert mem.coarse_latents is not None, f"memory arch {ssm_cfg.get('arch')!r} cannot draft for the DiT"
        self.ssm = SlotMemory(ssm_cfg)
        self.coarse_latents = mem.coarse_latents
        self.coarse_chunk = mem.coarse_chunk
        self.coarse_full_context = mem.coarse_full_context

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
        self.window_w = int(mcfg.get("window_w", 8))
        self.trans_scale = float(mcfg.get("trans_scale", 1.0))
        self.finetune_ssm = not bool(cfg.get("train", {}).get("freeze_memory", True))

        # Clean-stream rule; see configs/model/dit/memory_dit.yaml. Under block_causal a clean key carries
        # earlier clean chunks, so only the KV-cache rollout reproduces it.
        self.clean_stream = str(mcfg.get("clean_stream", "self"))
        assert self.clean_stream in ("self", "block_causal"), (
            f"clean_stream must be 'self' | 'block_causal'; got {self.clean_stream!r}"
        )

        # CONTEXT `cond` channels: the frame's own latent (then they duplicate the latent channels) or
        # the memory's draft of that frame, with 1 - tau_c in the mask channels. The drafts exist for
        # all T frames already and their read is chunk-causal, so this costs and leaks nothing.
        self.ctx_cond_draft = bool(mcfg.get("ctx_cond_draft", False))

        # Eval-only diagnostic of the absolute temporal RoPE index: the SINK sits at frame 0, so its
        # offset to a query grows with the rollout length. "near" recomputes the sink's key/value per
        # chunk at t_idx = s - W - 1. Set by the eval task; "absolute" is the trained behaviour.
        self.sink_t_mode = "absolute"

        # Draft source when no `coarse` is passed: "causal" (coarse_latents, deployable) or "oracle"
        # (coarse_full_context, the non-causal full-memory upper bound).
        self.ssm_mode = str(mcfg.get("ssm_mode", "causal"))
        assert self.ssm_mode in ("causal", "oracle"), (
            f"ssm_mode must be 'causal' | 'oracle'; got {self.ssm_mode!r}"
        )

        # Confidence conditioning as a trust channel: the mask channels carry 1 - tau_c (1 = fully
        # trusted draft). Disabled, the mask is all-ones, which is what Lyra 2.0 feeds.
        cc = mcfg.get("conf_cond", None)
        self.conf_cond = bool(cc.get("enabled", False)) if cc is not None else False
        # What the mask channels carry under conf_cond: "tau" = 1 - tau_c, "none" = constant 1. Under
        # "none" the draft corruption augmentation still runs, which separates the label's effect from
        # the augmentation's.
        self.conf_label = "tau"
        if self.conf_cond:
            self.conf_label = str(cc.get("label", "tau"))
            assert self.conf_label in ("tau", "none"), (
                f"conf_cond.label must be tau | none; got {self.conf_label!r}"
            )
            # conf_cond.k is not read: conf_to_tau has no gain.
            self.conf_alpha, self.conf_floor = resolve_conf_calibration(mcfg)
            self.conf_tau_max = float(cc.get("tau_max", 0.8))
            self.conf_p_stream = float(cc.get("p_stream", 0.0))  # train-time whole-stream dropout
            self.conf_p_cell = float(cc.get("p_cell", 0.0))  # train-time per-cell corruption
            self.conf_p_frame = float(cc.get("p_frame", 0.0))  # train-time whole-frame corruption
            self.conf_frame_shuffle = float(cc.get("frame_shuffle", 0.5))  # wrong-frame share of p_frame

        # Context-noise augmentation (train time): noise some CONTEXT frames and set their true t.
        cn = mcfg.get("ctx_noise", None)
        self.ctx_noise = bool(cn.get("enabled", False)) if cn is not None else False
        if self.ctx_noise:
            self.ctx_p_clip = float(cn.get("p_clip", 0.5))  # prob a clip's context is augmented
            self.ctx_p_frame = float(cn.get("p_frame", 0.5))  # per-frame prob within an augmented clip
            self.ctx_t_max = float(cn.get("t_max", 0.3))  # noise level ~ U(0, t_max]

        # [ latent(16) | mask(4) | cond(16) ] = 36, as DiTBidir, so the pretraining graft is a pure copy.
        # mask_ch = 4 is the Wan VAE's temporal fold, not a free parameter.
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

    def forward(
        self,
        latents: Tensor,
        c2w: Tensor,
        K: Tensor,
        noisy_gen: Tensor,
        t_gen: Tensor,
        coarse: Tensor | None = None,
        conf: Tensor | None = None,
    ) -> Tensor:
        """Run one whole-clip forward over ``[ sink | context | generation ]``.

        Args:
            latents: ``(B, T, C, H, W)`` clean latents (the memory's write stream, the sink and the
                context).
            c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world, pixel rate; folded to the latent
                frames for the PRoPE and passed whole to the memory.
            K: ``(B, PT, 3, 3)`` intrinsics, pixel rate.
            noisy_gen: ``(B, T-1, C, H, W)`` noised generation frames ``[1, T)``.
            t_gen: ``(B, C_chunks)`` diffusion timestep per generation chunk.
            coarse: ``(B, T, C, H, W)`` precomputed memory drafts; read from the memory when ``None``.
            conf: ``(B, T, H, W)`` confidence matching a precomputed ``coarse``; used under
                ``conf_cond`` only.

        Returns:
            ``(B, T-1, C, H, W)`` velocity prediction ``v = noise - x0`` on the generation frames.
        """
        B, T = latents.shape[:2]
        N, W = self.chunk_n, self.window_w
        device = latents.device
        T_gen = T - 1
        T_ctx = T - N
        assert noisy_gen.shape[1] == T_gen, (
            f"noisy_gen must cover gen frames [1, T) = {T_gen}; got {noisy_gen.shape[1]}"
        )

        if coarse is None:
            if self.ssm_mode == "oracle":
                coarse = self.coarse_full_context(
                    self.ssm,
                    latents,
                    c2w,
                    K,
                    grad=self.finetune_ssm,
                    use_chunk=True,
                    return_conf=self.conf_cond,
                )
            else:
                coarse = self.coarse_latents(
                    self.ssm, latents, c2w, K, N, grad=self.finetune_ssm, return_conf=self.conf_cond
                )

            if self.conf_cond:
                coarse, conf = coarse

        # Per-cell trust for the GENERATION mask channels: 1 - tau_c (tau_c = 0 is a perfect draft).
        tau_gen = None
        if self.conf_cond and conf is not None:
            tau_gen = self.conf_to_tau(conf[:, 1:T].detach())
            if self.training and (self.conf_p_stream > 0 or self.conf_p_cell > 0 or self.conf_p_frame > 0):
                coarse, tau_gen = self._augment_coarse(coarse, tau_gen)

        # Under label "none" the augmentation above still corrupted the draft; only the label is withheld.
        trust_gen = 1.0 if (tau_gen is None or self.conf_label == "none") else (1.0 - tau_gen).clamp(0.0, 1.0)

        # CONTEXT starts at frame 1 (frame 0 is the SINK's). The SINK is a known frame: cond = its own
        # latent, trust = 1.
        x_sink = self._patch_embed(self._with_cond(latents[:, 0:1], latents[:, 0:1], 1.0))

        ctx_lat, t_ctx_frame = self._noise_context(latents[:, 1:T_ctx])

        # CONTEXT frames [1, T_ctx) are the first T_ctx - 1 entries of the generation range, so they take
        # that slice of trust_gen: the label after _augment_coarse, which describes the corrupted draft
        # now in `coarse`. A trust re-derived from `conf` would describe the uncorrupted one.
        trust_ctx = trust_gen if isinstance(trust_gen, float) else trust_gen[:, : T_ctx - 1]
        x_ctx = self._patch_embed(
            self._ctx_block(ctx_lat, None if coarse is None else coarse[:, 1:T_ctx], trust_ctx)
        )
        # The draft enters here, as channels.
        x_gen = self._patch_embed(self._with_cond(noisy_gen, coarse[:, 1:T], trust_gen))
        x = torch.cat([x_sink, x_ctx, x_gen], dim=1)

        # Fold the pixel-rate trajectory to the latent frames with the memory's causal owners
        # (c2w[:, ::f]), so the PRoPE poses match the memory and the content.
        f = infer_fold(c2w.shape[1], T)
        c2w_lat, K_lat = c2w[:, ::f][:, :T], K[:, ::f][:, :T]
        idx = build_token_index(T, N, W, self.ppf, self.grid_w, device, use_coarse=False)
        P, P_inv = build_token_cams(c2w_lat.float(), K_lat.float(), idx, self.ppf, self.trans_scale)
        P = P.to(x.dtype)
        P_inv = P_inv.to(x.dtype)

        block_mask = build_chunk_blockmask(idx, N, W, device, self.sink_self_attend, self.clean_stream)

        # t = 0 on SINK/CONTEXT, t_gen[:, chunk] on GEN. The trust lives in the mask channels, so the
        # timestep axis carries only diffusion noise levels.
        off_gen = x_sink.shape[1] + x_ctx.shape[1]
        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=t_gen.dtype)
        gen_chunk = idx.chunk[off_gen:]
        t_tok[:, off_gen:] = t_gen.gather(1, gen_chunk[None].expand(B, -1))

        if t_ctx_frame is not None:
            t_tok[:, x_sink.shape[1] : x_sink.shape[1] + x_ctx.shape[1]] = t_ctx_frame.repeat_interleave(
                self.ppf, dim=1
            ).to(t_tok.dtype)

        e_time, e_mod = self.embed_timesteps(t_tok)

        t_idx_per_token = idx.t_idx[None].expand(B, x.shape[1])
        for block in self.blocks:
            block_args = (x, e_mod, (P, P_inv), self.freqs, t_idx_per_token, idx.h_pos, idx.w_pos, block_mask)

            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, *block_args, use_reentrant=False)
            else:
                x = block(*block_args)

        x_gen_out = x[:, off_gen:]
        e_time_gen = e_time[:, off_gen:]
        tokens = self._head_forward(x_gen_out, e_time_gen)
        v_pred = self._unpatchify(tokens, n_q=T_gen)
        return v_pred

    @torch.no_grad()
    def generate_chunk(
        self,
        mem: Tensor,
        coarse_chunk: Tensor,
        noisy_chunk: Tensor,
        c2w: Tensor,
        K: Tensor,
        t_chunk: Tensor,
        s: int,
        conf_chunk: Tensor | None = None,
        t_ctx: Tensor | None = None,
        ctx_coarse: Tensor | None = None,
        ctx_conf: Tensor | None = None,
    ) -> Tensor:
        """Run the compact single-chunk forward of one Euler step of the rollout.

        Builds only what the chunk may attend to, ``[ SINK | CONTEXT(window) | GEN(chunk) ]``, with the
        same geometry and mask producers as :meth:`forward`, so the cost scales with the window and the
        velocity matches the whole-clip one.

        Args:
            mem: ``(B, >= s, C, H, W)`` committed history (clean latents or the model's own generations).
            coarse_chunk: ``(B, n_read, C, H, W)`` coarse drafts of frames ``[s, s + n_read)``.
            noisy_chunk: ``(B, n_read, C, H, W)`` current noised generation frames.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
            K: ``(B, T, 3, 3)`` intrinsics, latent rate.
            t_chunk: ``(B,)`` diffusion timestep of this chunk's GEN tokens.
            s: Chunk start frame (``1 + t * N``).
            conf_chunk: ``(B, n_read, H, W)`` confidence of ``coarse_chunk``; used under ``conf_cond``
                only.
            t_ctx: ``(B, ctx_hi - ctx_lo)`` per-window-frame noise stamps (0 for clean frames, the
                residual level for generated ones), or ``None``. The content is not re-noised.
            ctx_coarse: ``(B, >= ctx_hi, C, H, W)`` drafts indexed like ``mem``, for the CONTEXT cond
                channels under ``ctx_cond_draft``; ``None`` keeps the own-latent cond.
            ctx_conf: ``(B, >= ctx_hi, H, W)`` confidence matching ``ctx_coarse``.

        Returns:
            ``(B, n_read, C, H, W)`` velocity prediction for frames ``[s, s + n_read)``.
        """
        assert self.clean_stream == "self", (
            "clean_stream='block_causal' makes a clean key depend on earlier clean chunks, which "
            "this compact rebuild cannot reproduce: it materializes only [s-W, s), so a context "
            "frame is built from fewer frames here than in forward(). Roll out through "
            "extend_clean_cache + generate_chunk_cached instead."
        )

        B = mem.shape[0]
        N, W = self.chunk_n, self.window_w
        device = mem.device
        T = c2w.shape[1]
        n_read = noisy_chunk.shape[1]
        f_hi = s + n_read
        ctx_lo, ctx_hi = max(1, s - W), min(s, T - N)  # capped like the whole-clip stream

        trust_chunk = self._trust_from_conf(conf_chunk)

        x_sink = self._patch_embed(self._with_cond(mem[:, 0:1], mem[:, 0:1], 1.0))
        if ctx_hi > ctx_lo:
            ctx = mem[:, ctx_lo:ctx_hi]
            x_ctx = self._patch_embed(
                self._ctx_block(
                    ctx,
                    None if ctx_coarse is None else ctx_coarse[:, ctx_lo:ctx_hi],
                    self._trust_from_conf(None if ctx_conf is None else ctx_conf[:, ctx_lo:ctx_hi]),
                )
            )
        else:  # empty window (chunk 0): sink-only clean context
            x_ctx = x_sink.new_zeros(B, 0, self.dim)

        x_gen = self._patch_embed(self._with_cond(noisy_chunk, coarse_chunk, trust_chunk))
        x = torch.cat([x_sink, x_ctx, x_gen], dim=1)

        idx = build_chunk_token_index(s, f_hi, W, N, T, self.ppf, self.grid_w, device, use_coarse=False)
        P, P_inv = build_token_cams(c2w.float(), K.float(), idx, self.ppf, self.trans_scale)
        P = P.to(x.dtype)
        P_inv = P_inv.to(x.dtype)

        block_mask = build_chunk_blockmask(idx, N, W, device, self.sink_self_attend, self.clean_stream)

        off_gen = x_sink.shape[1] + x_ctx.shape[1]
        t_tok = torch.zeros(B, x.shape[1], device=device, dtype=t_chunk.dtype)
        t_tok[:, off_gen:] = t_chunk[:, None]

        if t_ctx is not None and x_ctx.shape[1] > 0:
            t_tok[:, x_sink.shape[1] : x_sink.shape[1] + x_ctx.shape[1]] = t_ctx.repeat_interleave(
                self.ppf, dim=1
            ).to(t_tok.dtype)

        e_time, e_mod = self.embed_timesteps(t_tok)

        t_idx_per_token = idx.t_idx[None].expand(B, x.shape[1])
        for block in self.blocks:
            x = block(x, e_mod, (P, P_inv), self.freqs, t_idx_per_token, idx.h_pos, idx.w_pos, block_mask)

        tokens = self._head_forward(x[:, off_gen:], e_time[:, off_gen:])
        return self._unpatchify(tokens, n_q=n_read)

    # Cached rollout (chunkwise_attn/kv_cache.py): O(T), and the only exact path under
    # clean_stream="block_causal". Clean rows reach W // N chunks back; generation rows read a cache slice.

    @torch.no_grad()
    def extend_clean_cache(
        self,
        cache: CleanKVCache,
        mem: Tensor,
        upto: int,
        c2w: Tensor,
        K: Tensor,
        t_ctx_value: float | None = None,
        coarse: Tensor | None = None,
        conf: Tensor | None = None,
    ) -> None:
        """Compute the clean frames ``[cache.n_frames, upto)`` once and append them to ``cache``.

        Frame 0 is the SINK and ``[1, upto)`` the CONTEXT, so ``upto`` is the ``min(s, T - N)`` cap of
        :meth:`generate_chunk`. Exact under either clean-stream rule: a clean frame reads only chunks at
        or below its own.

        Args:
            cache: The cache to extend in place.
            mem: ``(B, >= upto, C, H, W)`` committed history.
            upto: Exclusive end frame; no-op when ``upto <= cache.n_frames``.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
            K: ``(B, T, 3, 3)`` intrinsics, latent rate.
            t_ctx_value: Context timestep stamp, or ``None`` for clean ``t = 0``. Must stay constant
                across calls (a cached key bakes it in).
            coarse: ``(B, >= upto, C, H, W)`` drafts indexed like ``mem``; required under
                ``ctx_cond_draft``, where :meth:`forward` conditions CONTEXT on them.
            conf: ``(B, >= upto, H, W)`` confidence matching ``coarse``; used under ``conf_cond``.
        """
        assert not (self.ctx_cond_draft and coarse is None), (
            "ctx_cond_draft=True needs the memory drafts for the clean frames; forward() conditions "
            "the context on them, so a cache built without them would not match the training input."
        )
        cache.assert_stamp(t_ctx_value)
        lo, hi = cache.n_frames, int(upto)
        if hi <= lo:
            return

        B = mem.shape[0]
        device = mem.device
        N, W = self.chunk_n, self.window_w

        # A clean chunk is appended whole: under SCAM its frames attend each other both ways.
        assert lo == 0 or (lo - 1) % N == 0, (
            f"cache must extend on a clean-chunk boundary (1 + k*{N}); got lo={lo}"
        )

        # Only this block's rows of the clean-stream rule: the full (S, S) square is O(T^2).
        idx = _assemble_token_index(
            [0], list(range(1, hi)), [], N, self.ppf, self.grid_w, device, use_coarse=False
        )
        allow = clean_row_mask(
            idx.group, idx.frame, lo * self.ppf, hi * self.ppf, N, W, self.sink_self_attend, self.clean_stream
        )
        new = slice(lo * self.ppf, hi * self.ppf)

        # The conditioning forward() builds. The SINK is split out: its cond is the clean latent, so it
        # keeps trust = 1 instead of a draft's tau_c.
        lat = mem[:, lo:hi]
        ctx_lo = max(lo, 1)
        blocks = []
        if lo == 0:
            blocks.append(self._with_cond(mem[:, 0:1], mem[:, 0:1], 1.0))

        if hi > ctx_lo:
            blocks.append(
                self._ctx_block(
                    mem[:, ctx_lo:hi],
                    None if coarse is None else coarse[:, ctx_lo:hi],
                    self._trust_from_conf(None if conf is None else conf[:, ctx_lo:hi]),
                )
            )

        x = self._patch_embed(torch.cat(blocks, dim=1) if len(blocks) > 1 else blocks[0])
        assert x.shape[1] == lat.shape[1] * self.ppf, "clean block lost frames in the sink split"
        if lo == 0:
            cache.sink_lat = mem[:, 0:1]
        # sink_t_mode="near": the rows being committed see the sink just below their window.
        sink_kv = (
            self._sink_kv(cache.sink_lat, c2w, K, lo - W - 1)
            if (self.sink_t_mode == "near" and lo > 0)
            else None
        )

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
                k_prev=None
                if i >= len(cache.k)
                else (
                    cache.k[i]
                    if sink_kv is None
                    else torch.cat([sink_kv[i][0], cache.k[i][:, :, self.ppf :]], 2)
                ),
                v_prev=None
                if i >= len(cache.v)
                else (
                    cache.v[i]
                    if sink_kv is None
                    else torch.cat([sink_kv[i][1], cache.v[i][:, :, self.ppf :]], 2)
                ),
                mask=allow,
            )
            cache.append(i, k, v)

        cache.n_frames = hi

    @torch.no_grad()
    def generate_chunk_cached(
        self,
        cache: CleanKVCache,
        coarse_chunk: Tensor,
        noisy_chunk: Tensor,
        c2w: Tensor,
        K: Tensor,
        t_chunk: Tensor,
        s: int,
        conf_chunk: Tensor | None = None,
    ) -> Tensor:
        """Predict the velocity of chunk ``s`` for one Euler step, reading the clean prefix from ``cache``.

        Matches :meth:`generate_chunk` under ``clean_stream="self"`` and
        :meth:`forward` under either rule. Attention is not dense as in ``DiTCausal``: the context is a
        ``W``-frame window, so the generation rows get a mask selecting the sink plus cached frames
        ``[s - W, s)``.

        Args:
            cache: Clean prefix cache, extended to ``min(s, T - N)`` frames.
            coarse_chunk: ``(B, n_read, C, H, W)`` coarse drafts of frames ``[s, s + n_read)``.
            noisy_chunk: ``(B, n_read, C, H, W)`` current noised generation frames.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased camera-to-world, latent rate.
            K: ``(B, T, 3, 3)`` intrinsics, latent rate.
            t_chunk: ``(B,)`` diffusion timestep of this chunk's GEN tokens.
            s: Chunk start frame (``1 + t * N``).
            conf_chunk: ``(B, n_read, H, W)`` confidence of ``coarse_chunk``; used under ``conf_cond``
                only.

        Returns:
            ``(B, n_read, C, H, W)`` velocity prediction for frames ``[s, s + n_read)``.
        """
        B = noisy_chunk.shape[0]
        device = noisy_chunk.device
        T = c2w.shape[1]
        N, W = self.chunk_n, self.window_w
        n_read = noisy_chunk.shape[1]
        f_hi = s + n_read

        assert cache.n_frames == min(s, T - N), (
            f"cache holds {cache.n_frames} clean frames but chunk s={s} reads {min(s, T - N)}; "
            "call extend_clean_cache before generating this chunk"
        )

        idx = _assemble_token_index(
            [], [], list(range(s, f_hi)), N, self.ppf, self.grid_w, device, use_coarse=False
        )
        assert int(idx.chunk.unique().numel()) == 1, (
            f"cached decode needs one chunk per call; frames [{s}, {f_hi}) span "
            f"chunks {idx.chunk.unique().tolist()}"
        )

        trust_chunk = self._trust_from_conf(conf_chunk)

        x = self._patch_embed(self._with_cond(noisy_chunk, coarse_chunk, trust_chunk))
        P, P_inv = build_token_cams(c2w.float(), K.float(), idx, self.ppf, self.trans_scale)
        cam = (P.to(x.dtype), P_inv.to(x.dtype))
        sink_kv = self._sink_kv(cache.sink_lat, c2w, K, s - W - 1) if self.sink_t_mode == "near" else None

        # Generation rows over [cache | own chunk]: the sink and the window [s-W, s) of the cache, then
        # the chunk itself in full.
        f_cache = torch.arange(cache.n_frames, device=device).repeat_interleave(self.ppf)
        allow_cache = (f_cache == 0) | ((f_cache >= s - W) & (f_cache < s))
        mask = torch.cat(
            [allow_cache[None].expand(x.shape[1], -1), x.new_ones(x.shape[1], x.shape[1], dtype=torch.bool)],
            dim=1,
        )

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
                k_prev=cache.k[i]
                if sink_kv is None
                else torch.cat([sink_kv[i][0], cache.k[i][:, :, self.ppf :]], 2),
                v_prev=cache.v[i]
                if sink_kv is None
                else torch.cat([sink_kv[i][1], cache.v[i][:, :, self.ppf :]], 2),
                mask=mask,
            )

        tokens = self._head_forward(x, e_time)
        return self._unpatchify(tokens, n_q=n_read)

    @torch.no_grad()
    def _sink_kv(self, sink_lat: Tensor, c2w: Tensor, K: Tensor, t_value: int) -> list[tuple[Tensor, Tensor]]:
        """Recompute the per-layer ``(k, v)`` of the SINK block at temporal index ``t_value``.

        The sink attends only the sink block or itself, so its key/value depend on nothing else;
        ``t_value = 0`` reproduces the cache's own entries.

        Args:
            sink_lat: ``(B, 1, C, H, W)`` frame-0 latent (``cache.sink_lat``).
            c2w: ``(B, T, 4, 4)`` latent-rate cameras; only frame 0 is read.
            K: ``(B, T, 3, 3)`` intrinsics.
            t_value: Temporal RoPE index set on the sink tokens (clamped at 0).

        Returns:
            One ``(k, v)`` pair per layer.
        """
        assert sink_lat is not None, "cache.sink_lat is unset; extend_clean_cache must have built frame 0"
        B = sink_lat.shape[0]
        device = sink_lat.device
        idx = _assemble_token_index(
            [0], [], [], self.chunk_n, self.ppf, self.grid_w, device, use_coarse=False
        )
        x = self._patch_embed(self._with_cond(sink_lat, sink_lat, 1.0))
        P, P_inv = build_token_cams(c2w.float(), K.float(), idx, self.ppf, self.trans_scale)
        cam = (P.to(x.dtype), P_inv.to(x.dtype))
        _, e_mod = self.embed_timesteps(torch.zeros(B, x.shape[1], device=device, dtype=torch.float32))
        t_idx = torch.full((B, x.shape[1]), max(0, int(t_value)), device=device, dtype=torch.long)
        # block_causal opens the whole SINK block to every clean row, so only the `self` stream without
        # sink_self_attend keeps the sink rows diagonal.
        dense = self.sink_self_attend or self.clean_stream == "block_causal"
        mask = None if dense else torch.eye(x.shape[1], dtype=torch.bool, device=device)

        out = []
        for block in self.blocks:
            x, k, v = cached_block(block, x, e_mod, cam, self.freqs, t_idx, idx.h_pos, idx.w_pos, mask=mask)
            out.append((k, v))

        return out
