"""MilliVid-protocol rollout for the Minecraft DiT: a GT context, then DDIM chunks drafted by a frozen memory."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor

from src.model.dit.base.millivid.action_encoder import ACTION_CHANNELS
from src.model.dit.memory_cond import conf_to_tau
from src.model.memory.frozen import draft_chunk as read_draft
from src.model.memory.frozen import resolve_conf_calibration
from src.model.memory.slot.coarse import CoarseRoller


def actions_from_onehot(action: Tensor, device) -> Tensor:
    """Build upstream's ``(T, ACTION_CHANNELS)`` carrier from a one-hot action track.

    ``ActionEncoder`` reads only column 0; the width is kept so a MilliVid-format dataset drops in.
    LoopCraft stores 3 classes with frame 0 as class 0, so nothing is remapped (the bounds assertion in
    ``MilliVidDiTI2V.forward`` catches a dataset that differs).
    """
    index = action.argmax(dim=-1) if action.ndim == 2 else action
    out = torch.zeros(index.shape[0], ACTION_CHANNELS, device=device, dtype=torch.float32)
    out[:, 0] = index.to(device).float()
    return out


@torch.no_grad()
def ddim_sample_chunk(
    model,
    schedule,
    clip: Tensor,
    actions: Tensor,
    coarse: Tensor,
    trust: Tensor | None,
    num_gen: int,
    num_steps: int,
    generator: torch.Generator,
    dtype: torch.dtype,
    guidance: float = 1.0,
    null_coarse: Tensor | None = None,
) -> Tensor:
    """Denoise one chunk with MilliVid's sampler: deterministic DDIM over the cosine-VP schedule.

    Ported from upstream's ``denoise`` / ``generate`` (``source/model/model_video_universal.py``). The
    state is the ``(x, eps)`` pair: each step re-forms ``x_t`` at the current level, predicts ``v`` and
    updates both halves from the same ``x_t`` and ``v``::

        x_t   = alpha_t * x + sigma_t * eps
        v     = model(x_t)
        x     = alpha_t * x_t - sigma_t * v
        eps   = alpha_t * v   + sigma_t * x_t

    ``t`` sweeps ``linspace(1, 0, num_steps)`` (1 is pure noise); ``x`` starts at 0 as upstream does.

    Args:
        model: The unwrapped :class:`MilliVidDiTI2V`.
        schedule: The run's noise schedule; ``cosine_vp`` for the trained weights.
        clip: ``(1, W + num_gen, C, H, W)`` latents; only the leading context frames are read.
        actions: ``(1, W + num_gen, ACTION_CHANNELS)``.
        coarse: ``(1, num_gen, C, H, W)`` memory draft of this chunk.
        trust: ``(1, num_gen, H, W)`` per-cell trust, or None.
        num_gen: Frames generated in this chunk.
        num_steps: DDIM steps (50 in MilliVid's protocol).
        generator: RNG of the initial noise.
        dtype: Compute dtype.
        guidance: Draft guidance scale ``w``: ``v = v_null + w * (v_draft - v_null)``. 1.0 is plain
            sampling and skips the second forward.
        null_coarse: The null draft, fixed for the whole chunk; required when ``guidance != 1``.

    Returns:
        The ``(1, num_gen, C, H, W)`` denoised latents (the sampler's ``x`` at ``t = 0``).
    """
    guided = guidance != 1.0
    assert not guided or null_coarse is not None, "draft guidance needs the null draft"
    zero_trust = None
    if guided:
        zero_trust = torch.zeros(clip.shape[0], num_gen, *clip.shape[-2:], device=clip.device)
    shape = (clip.shape[0], num_gen, *clip.shape[2:])
    x = torch.zeros(shape, device=clip.device, dtype=torch.float32)
    eps = torch.empty(shape, device=clip.device, dtype=torch.float32).normal_(generator=generator)

    for t_scalar in torch.linspace(1.0, 0.0, num_steps):
        t_gen = torch.full((clip.shape[0], 1), float(t_scalar), device=clip.device)
        alpha, sigma = schedule.broadcast(t_gen.expand(-1, num_gen), x.ndim)
        x_t = alpha * x + sigma * eps

        with torch.autocast("cuda", dtype=dtype):
            v = model(clip, x_t.to(dtype), t_gen, actions, coarse=coarse.to(dtype), trust=trust)
            if guided:
                v_null = model(
                    clip, x_t.to(dtype), t_gen, actions, coarse=null_coarse.to(dtype), trust=zero_trust
                )
                v = v_null.float() + guidance * (v.float() - v_null.float())

        v = v.float()
        x, eps = alpha * x_t - sigma * v, alpha * v + sigma * x_t

    return x


@torch.no_grad()
def rollout_episode(
    model,
    ssm,
    schedule,
    latents: Tensor,
    actions: Tensor,
    c2w: Tensor,
    K: Tensor,
    num_ctx: int,
    num_gen: int,
    first_gen: int,
    num_steps: int,
    seed: int,
    cfg_model: DictConfig,
    dtype: torch.dtype,
    ablate_draft: bool = False,
    freeze_memory: bool = False,
    write_policy: str = "always",
    novel_tau: float = 0.35,
    draft_guidance: float = 1.0,
    roller: bool = False,
    roller_hoist: bool = True,
    trust_override: float | None = None,
) -> dict:
    """Generate ``[first_gen, T)`` autoregressively under MilliVid's protocol.

    Ground truth fills the buffer up to ``first_gen``; from there each chunk reads the memory at its own
    boundary, denoises ``num_gen`` frames and commits them to the buffer. The buffer is both the memory's
    source and the DiT's context window, so both see the model's own output from the second chunk on.

    Args:
        model: The unwrapped :class:`MilliVidDiTI2V`.
        ssm: The frozen memory.
        schedule: The run's noise schedule.
        latents: ``(1, T, C, H, W)`` GT latents of the whole episode.
        actions: ``(1, T, ACTION_CHANNELS)``.
        c2w: ``(1, T, 4, 4)`` frame-0-rebased cameras.
        K: ``(1, T, 3, 3)`` intrinsics.
        num_ctx: DiT context window width.
        num_gen: Frames per chunk.
        first_gen: First generated frame (256 in MilliVid's protocol).
        num_steps: DDIM steps per chunk.
        seed: Seed of the chunk noise.
        cfg_model: The run's ``model`` block, for ``conf_cond`` and ``ssm_use_chunk``.
        dtype: Compute dtype.
        ablate_draft: Feed the DiT the trained null draft (noise draft, zero trust) instead of the
            memory's. The returned ``draft`` is still the real one.
        freeze_memory: Hold the store at the GT prefill ``[0, first_gen)`` (via the reader's
            ``write_mask``), so every draft is pure recall.
        write_policy: ``always`` commits every generated chunk to the store; ``novel`` only one whose
            draft was untrusted (chunk-mean trust label above ``novel_tau``).
        novel_tau: Gate threshold on the chunk-mean trust label; tune it per memory.
        draft_guidance: Classifier-free guidance scale on the draft (see :func:`ddim_sample_chunk`);
            above 1 costs two DiT forwards per step.
        roller: Read the drafts from an incremental store (:class:`CoarseRoller`) instead of
            re-prefilling ``[0, s)`` at every chunk boundary.
        roller_hoist: Encode every camera address once up front and slice it per chunk.
        trust_override: Ablation: replace the estimated per-cell trust fed to the DiT with this constant
            (0.0 = the draft is worthless, 1.0 = exact).

    Returns:
        ``pred`` and ``draft`` ``(1, n_gen, C, H, W)`` and ``conf`` ``(1, n_gen, H, W)`` (or None) over
        frames ``[first_gen, T)``, and ``write_frac``, the share of gated chunks written (None unless
        ``novel``).
    """
    total = latents.shape[1]
    buf = latents.clone()
    buf[:, first_gen:] = 0  # nothing past the context is known
    draft_buf = torch.zeros_like(latents)
    cc = cfg_model.get("conf_cond", None)
    use_conf = bool(cc.get("enabled", False)) if cc is not None else False
    label_on = use_conf and str(cc.get("label", "tau")) != "none"
    # The calibration is resolved from the memory run's own config.
    conf_alpha_eff, conf_floor_eff = resolve_conf_calibration(cfg_model) if use_conf else (0.0, 0.0)
    use_chunk = bool(cfg_model.get("ssm_use_chunk", True))
    conf_buf = torch.ones(1, total, *latents.shape[-2:], device=latents.device) if use_conf else None

    # The store's write mask over the episode: GT always in, generated chunks only when the gate admits
    # them (freeze_memory admits none).
    gate_writes = write_policy == "novel" and not freeze_memory
    assert write_policy in ("always", "novel"), f"write_policy must be always | novel; got {write_policy!r}"
    assert not gate_writes or use_conf, "write_policy=novel needs the memory conf head"
    store_mask = torch.zeros(1, total, dtype=torch.bool, device=latents.device)
    store_mask[:, :first_gen] = True
    n_written = n_gated = 0

    # Incremental store: the GT context is prefilled once instead of once per chunk boundary; its drafts
    # match the reference reader's up to rounding.
    roll = None
    if roller:
        roll = CoarseRoller(ssm, use_chunk=use_chunk)
        if roller_hoist:  # cameras are known up front: encode every address once, slice per chunk
            roll.hoist(c2w, K)
        roll.advance(buf[:, :first_gen], c2w, K)

    gen = torch.Generator(device=latents.device).manual_seed(seed)
    for s in range(first_gen, total, num_gen):
        n_g = min(num_gen, total - s)
        # The draft is read from the current buffer [0, s): GT up to first_gen, then the model's own
        # generations, minus whatever the mask keeps out of the store.
        wmask = None
        if freeze_memory:
            wmask = torch.arange(s, device=latents.device)[None] < first_gen
        elif gate_writes:
            wmask = store_mask[:, :s]

        if roll is not None:
            # The incremental store skips a chunk by not advancing over it (see below).
            got = roll.read(n_g, c2w, K, return_conf=use_conf)
            coarse, conf = got if use_conf else (got, None)
        else:
            coarse, conf = read_draft(ssm, buf, c2w, K, s, n_g, use_conf, use_chunk, write_mask=wmask)
        draft_buf[:, s : s + n_g] = coarse.to(draft_buf.dtype)

        trust = None
        if use_conf and conf is not None:
            conf_buf[:, s : s + n_g] = conf.float()
            if label_on:
                tau = conf_to_tau(conf, conf_alpha_eff, float(cc.get("tau_max", 0.8)), conf_floor_eff)
                trust = (1.0 - tau).clamp(0.0, 1.0)

                if trust_override is not None:
                    trust = torch.full_like(trust, float(trust_override))

            if gate_writes:
                # The gate shares the label's linear confidence-to-tau map.
                gate_tau = conf_to_tau(conf, conf_alpha_eff, float(cc.get("tau_max", 0.8)), conf_floor_eff)
                novel = bool(gate_tau.mean() > novel_tau)
                store_mask[:, s : s + n_g] = novel
                n_written += int(novel)
                n_gated += 1

        clip = buf[:, s - num_ctx : s + n_g]
        act = actions[:, s - num_ctx : s + n_g]
        fed, fed_trust = coarse, trust
        if ablate_draft:  # the p_stream null branch: noise draft, zero trust
            fed = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=gen)
            fed_trust = torch.zeros(
                coarse.shape[0], n_g, *coarse.shape[-2:], device=coarse.device, dtype=torch.float32
            )

        null = None
        if draft_guidance != 1.0:
            null = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=gen)
        x = ddim_sample_chunk(
            model, schedule, clip, act, fed, fed_trust, n_g, num_steps, gen, dtype,
            guidance=draft_guidance, null_coarse=null,
        )  # fmt: skip
        buf[:, s : s + n_g] = x.to(buf.dtype)  # commit: the window and the memory both see this
        if roll is not None:
            write_this = not freeze_memory and (bool(store_mask[0, s]) if gate_writes else True)
            if write_this:
                roll.advance(buf[:, s : s + n_g], c2w, K)

    return {
        "pred": buf[:, first_gen:],
        "draft": draft_buf[:, first_gen:],
        "conf": None if conf_buf is None else conf_buf[:, first_gen:],
        "write_frac": None if not gate_writes else n_written / max(1, n_gated),
    }
