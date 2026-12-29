"""Train-time corruption shared by the DiT trainers and their evals.

The noised generation stream and its target (per chunk for the Wan-style DiTs, one level per clip for
MilliVid's), and the Minecraft DiT's augmentations of the draft and of the context window. Every random
draw takes an optional generator, so an eval can seed it without touching the training stream.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.diffusion.noise_schedule import NoiseSchedule, RectifiedFlow


def num_chunks(T: int, N: int) -> int:
    """Return the number of generation chunks covering frames ``[1, T)`` at ``N`` frames each."""
    return (T - 1 + N - 1) // N


def frame_chunk_ids(T: int, N: int, device) -> Tensor:
    """Return the chunk id ``(T - 1,)`` of each generation frame: ``f in [1, T)`` -> ``(f - 1) // N``."""
    return (torch.arange(1, T, device=device) - 1) // N


def build_noisy_gen(
    latents: Tensor,
    t_gen: Tensor,
    N: int,
    schedule: NoiseSchedule | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Noise the generation frames ``[1, T)`` at one level per chunk and return the target.

    The schedule owns both the ``t -> (alpha, sigma)`` map and the target it implies.

    Args:
        latents: ``(B, T, C, H, W)`` clean latents (frame 0 is the I2V condition).
        t_gen: ``(B, C_chunks)`` diffusion timestep per chunk.
        N: Frames per generation chunk.
        schedule: Noise schedule / prediction parameterization; defaults to ``RectifiedFlow``
            (``noisy = (1 - t) x0 + t eps``, ``v = eps - x0``).
        generator: Optional RNG for the noise.

    Returns:
        ``(noisy_gen, v_target, t_frame)``: the first two ``(B, T - 1, C, H, W)`` fp32, ``t_frame``
        ``(B, T - 1)`` the per-frame level (needed to recover ``x0``).
    """
    B, T = latents.shape[:2]
    gt_q = latents[:, 1:].float()
    chunk_ids = frame_chunk_ids(T, N, latents.device)
    t_frame = t_gen.gather(1, chunk_ids[None].expand(B, -1))
    noise = torch.randn(gt_q.shape, device=gt_q.device, dtype=gt_q.dtype, generator=generator)
    noisy_gen, v_target = (schedule or RectifiedFlow()).add_noise(gt_q, noise, t_frame)
    return noisy_gen, v_target, t_frame


def add_v_stats(
    running: dict, tensors: dict, schedule: NoiseSchedule | None = None, num_ctx: int = 1
) -> None:
    """Add one v-prediction step's cheap diagnostics to a trainer's interval sums.

    Reads ``latents``, ``noisy_gen``, ``v_pred``, ``v_target`` and ``t_frame`` (as ``build_noisy_gen``
    returns them) from ``tensors``. Adds the per-frame v-MSE by noise-level tercile (``v_lo`` / ``v_mid`` /
    ``v_hi`` with their counts ``n_*``: which sub-task is learning), the x0-space MSE (``mse_x0``,
    comparable to ``eval/psnr_x0``) and the variance ratio (``v_ratio``; far below 1 is variance collapse,
    i.e. blur).

    Args:
        running: The interval sums, updated in place.
        tensors: The step's tensors.
        schedule: The schedule that maps the prediction back to x0; None is rectified flow
            (``x0 = x_t - t * v``).
        num_ctx: Leading clean frames of ``latents``; the generation frames follow them.
    """
    latents, noisy_gen = tensors["latents"], tensors["noisy_gen"]
    v_target, t_frame = tensors["v_target"], tensors["t_frame"]
    with torch.no_grad():
        vp = tensors["v_pred"].float()
        gt_q = latents[:, num_ctx:].float()
        v_pf = (vp - v_target).pow(2).mean(dim=(2, 3, 4))  # (B, T-1) per-frame v-MSE
        lo, hi = t_frame < 1 / 3, t_frame >= 2 / 3
        mid = ~(lo | hi)
        for k_, msk in (("lo", lo), ("mid", mid), ("hi", hi)):
            running[f"v_{k_}"] += float(v_pf[msk].sum())
            running[f"n_{k_}"] += float(msk.sum())

        if schedule is None:
            x0_pred = noisy_gen - t_frame[..., None, None, None] * vp
        else:
            x0_pred = schedule.to_x0(noisy_gen, vp, t_frame)
        running["mse_x0"] += float((x0_pred - gt_q).pow(2).mean())
        running["v_ratio"] += float(vp.std() / v_target.std().clamp_min(1e-8))


def build_noisy_clip(
    latents: Tensor,
    t_gen: Tensor,
    schedule: NoiseSchedule,
    generator: torch.Generator | None = None,
    num_gen: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Noise the trailing ``num_gen`` frames at one shared level and return the target.

    With bidirectional attention every token a query sees must sit at the query's noise level, so the
    whole chunk is one block at one ``t``.

    Args:
        latents: ``(B, T, C, H, W)`` clean latents; the leading ``T - num_gen`` frames are context.
        t_gen: ``(B, 1)`` the chunk's noise level.
        schedule: Noise schedule / prediction parameterization (``cosine_vp`` for MilliVid weights).
        generator: Optional RNG for the noise.
        num_gen: Generation frames at the end of the clip; defaults to ``T - 1`` (one context frame).

    Returns:
        ``(noisy_gen, v_target, t_frame)``: the first two ``(B, num_gen, C, H, W)`` fp32, ``t_frame``
        ``(B, num_gen)`` the per-frame level.
    """
    num_gen = latents.shape[1] - 1 if num_gen is None else num_gen
    gt = latents[:, -num_gen:].float()
    t_frame = t_gen.expand(-1, num_gen)
    noise = torch.randn(gt.shape, device=gt.device, dtype=gt.dtype, generator=generator)
    noisy_gen, v_target = schedule.add_noise(gt, noise, t_frame)
    return noisy_gen, v_target, t_frame


def augment_draft(coarse: Tensor, tau: Tensor, cc, generator=None) -> tuple[Tensor, Tensor]:
    """Corrupt the memory's draft at train time so the tau label must be consulted.

    Otherwise ``tau`` is a deterministic function of the honest draft's ``conf`` and the label carries
    no information. Three corruptions, each a no-op at rate 0:

      * ``p_stream``: the whole draft becomes noise at ``tau = 1`` (prior-only mode, the null branch).
      * ``p_frame``: frames are blended toward noise (exact label) or replaced with another frame's
        draft at ``tau = 1``.
      * ``p_cell``: cells blended toward noise, label raised to match.

    Args:
        coarse: ``(B, G, C, H, W)`` the draft.
        tau: ``(B, G, H, W)`` its per-cell trust label.
        cc: The ``model.conf_cond`` config block.
        generator: Optional RNG.

    Returns:
        ``(coarse, tau)`` corrupted, same shapes.
    """
    coarse, tau = coarse.clone(), tau.clone()
    batch, num_gen = tau.shape[:2]
    device = tau.device

    def _rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    p_stream = float(cc.get("p_stream", 0.0))
    if p_stream > 0:
        drop = _rand(batch) < p_stream
        if drop.any():
            coarse[drop] = torch.randn_like(coarse[drop])
            tau[drop] = 1.0

    p_frame = float(cc.get("p_frame", 0.0))
    if p_frame > 0 and num_gen > 1:
        sel = _rand(batch, num_gen) < p_frame
        shuf = sel & (_rand(batch, num_gen) < float(cc.get("frame_shuffle", 0.5)))
        blend = sel & ~shuf
        if shuf.any():
            # An offset in [1, G) makes the donor a different frame of the same chunk.
            offset = torch.randint(1, num_gen, (batch, num_gen), device=device, generator=generator)
            src = (torch.arange(num_gen, device=device)[None] + offset) % num_gen
            donor = torch.gather(coarse, 1, src[:, :, None, None, None].expand_as(coarse))
            coarse = torch.where(shuf[:, :, None, None, None].expand_as(coarse), donor, coarse)
            tau = torch.where(shuf[:, :, None, None], torch.ones_like(tau), tau)
        if blend.any():
            level = _rand(batch, num_gen)
            lb = level[:, :, None, None, None]
            mixed = (1.0 - lb) * coarse + lb * torch.randn_like(coarse)
            coarse = torch.where(blend[:, :, None, None, None].expand_as(coarse), mixed, coarse)
            tau = torch.where(blend[:, :, None, None], torch.maximum(tau, level[:, :, None, None]), tau)

    p_cell = float(cc.get("p_cell", 0.0))
    if p_cell > 0:
        sel = torch.rand_like(tau) < p_cell
        level = torch.rand_like(tau)
        mixed = (1.0 - level[:, :, None]) * coarse + level[:, :, None] * torch.randn_like(coarse)
        coarse = torch.where(sel[:, :, None].expand_as(mixed), mixed, coarse)
        tau = torch.where(sel, torch.maximum(tau, level), tau)

    return coarse, tau


def apply_ctx_noise(
    clip: Tensor,
    num_ctx: int,
    schedule: NoiseSchedule,
    cn,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Corrupt the context window and return the per-frame levels to stamp.

    Two mechanisms, drawn per clip:

    * ``p_frame``: noise context frames at levels ``U(0, t_max]`` (exposure bias: at inference the
      window holds the model's own generations).
    * ``p_blank``: set every context frame to ``t = 1`` so the draft is the only source.

    The corruption uses the run's schedule (``x_t = alpha * x0 + sigma * eps``), so a stamped ``t`` means
    the same as a generation frame's.

    Args:
        clip: ``(B, num_ctx + num_gen, C, H, W)``; only the leading ``num_ctx`` frames are touched.
        num_ctx: Context window width.
        schedule: The run's noise schedule.
        cn: The ``model.ctx_noise`` config block.
        generator: Optional RNG.

    Returns:
        ``(clip, t_ctx)``: ``clip`` is a modified copy when anything fired, ``t_ctx`` the
        ``(B, num_ctx)`` levels to pass to the model (None when nothing fired).
    """
    b, device = clip.shape[0], clip.device

    def _rand(*shape: int) -> Tensor:
        return torch.rand(*shape, device=device, generator=generator)

    blank = _rand(b) < float(cn.get("p_blank", 0.0))
    clip_on = (_rand(b) < float(cn.get("p_clip", 0.5))) & ~blank
    frame_on = (_rand(b, num_ctx) < float(cn.get("p_frame", 0.5))) & clip_on[:, None]
    t_ctx = _rand(b, num_ctx) * float(cn.get("t_max", 0.3)) * frame_on
    t_ctx = torch.where(blank[:, None], torch.ones_like(t_ctx), t_ctx)
    if not bool((t_ctx > 0).any()):
        return clip, None

    ctx = clip[:, :num_ctx]
    alpha, sigma = schedule.broadcast(t_ctx, ctx.ndim)
    eps = torch.empty(ctx.shape, device=device, dtype=torch.float32).normal_(generator=generator)
    clip = clip.clone()
    clip[:, :num_ctx] = (alpha * ctx.float() + sigma * eps).to(clip.dtype)
    return clip, t_ctx


def apply_stale_context(
    latents: Tensor,
    actions: Tensor,
    s: int,
    num_ctx: int,
    num_gen: int,
    cn,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cut each clip, giving some of them an older context window than the one before ``s``.

    A stale clip reads its context from ``[s - d - W, s - d)`` while its generation frames stay
    ``[s, s + G)`` and its draft still comes from memory ``[0, s)``: the window disagrees with the target
    by ``d`` frames of motion and only the pose-aligned draft knows the truth, as when generated context
    drifts in a rollout. Nothing marks a stale clip.

    Args:
        latents: ``(B, window, C, H, W)``.
        actions: ``(B, window, A)``; stale context frames keep their own actions.
        s: The generation boundary.
        num_ctx: Context width ``W``.
        num_gen: Generation frames ``G``.
        cn: The ``model.ctx_noise`` block; reads ``p_stale`` and ``stale_max``.
        generator: Optional RNG.

    Returns:
        ``(clip, act, d)``: ``d`` is the ``(B,)`` delay per clip, 0 where untouched and capped at
        ``s - W`` so the window never starts before frame 0.
    """
    b, device = latents.shape[0], latents.device
    on = torch.rand(b, device=device, generator=generator) < float(cn.get("p_stale", 0.0))
    d = torch.randint(1, int(cn.get("stale_max", 48)) + 1, (b,), device=device, generator=generator)
    d = d.clamp(max=s - num_ctx) * on
    idx = (torch.arange(-num_ctx, num_gen, device=device) + s).repeat(b, 1)
    idx[:, :num_ctx] -= d[:, None]
    clip = torch.gather(latents, 1, idx[:, :, None, None, None].expand(-1, -1, *latents.shape[2:]))
    act = torch.gather(actions, 1, idx[:, :, None].expand(-1, -1, actions.shape[-1]))
    return clip, act, d
