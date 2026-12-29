"""Reverse-leg generation for the full-history causal DiT: prefill a clean KV cache, generate the rest.

Kept apart from ``rollout.causal`` so the trainer's sampler import does not pull in the VAE and the
reversal-set helpers.
"""

from __future__ import annotations

import torch

from src.data.camera_geometry import rebase_c2w
from src.data.frames import infer_fold
from src.diffusion.wan_shift import apply_wan_shift
from src.model.chunkwise_attn.kv_cache import CleanKVCache
from src.model.chunkwise_attn.rolling_cache import (
    extend_clean_cache_windowed,
    generate_chunk_rolling,
)
from src.model.dit.dit_causal import CLEAN_STREAM
from src.model.vae.vae_utils import vae_encode
from src.tasks.reversal_common import decode_uint8


def prefill_boundaries(lt_mem: int, n: int, step_frames: int) -> list[int]:
    """Return chunk-aligned ``upto`` values walking the cache from frame 0 to ``lt_mem`` in bounded steps.

    Bounded steps keep the allow mask of one ``extend_clean_cache`` call small; the split is exact. Every
    boundary sits at ``1 + k*n``, as ``extend_clean_cache`` asserts.

    Args:
        lt_mem: Latent frames of the memory prefix (on the chunk grid after the caller's trim).
        n: Frames per chunk.
        step_frames: Requested frames per cache-build call, rounded down to whole chunks.

    Returns:
        The ascending ``upto`` boundaries, ending at ``lt_mem``.
    """
    step = max(n, (int(step_frames) // n) * n)
    return [*range(1 + step, lt_mem, step), lt_mem]


@torch.no_grad()
def causal_generate_reverse(
    model,
    full: dict,
    legs,
    n_steps: int,
    wan_shift: float,
    seed: int,
    vae_enc,
    vae_dec,
    dtype: torch.dtype,
    device: str,
    ctx_residual_t: float = 0.0,
    prefill_frames: int = 48,
    teacher_force: bool = False,
    turn_in_memory: bool = True,
    context_window: int | None = None,
    rolling_cache: bool = False,
) -> dict:
    """AR-generate the backward leg from a forward(+turn)-prefilled clean KV cache.

    Trims the memory leg's front so generation starts on the DiT chunk grid, encodes the trimmed clip
    once and prefills the cache with the memory-owned latents. Each remaining chunk takes ``n_steps``
    Euler steps against the cached clean prefix and is committed as context for the later ones. GT and
    generation are decoded with the memory latents as causal context and sliced at the memory pixel
    boundary.

    Args:
        model: The unwrapped :class:`~src.model.dit.dit_causal.DiTCausal`.
        full: The episode's ``image`` / ``c2w`` / ``K`` (and optional ``seen_mask``) over all legs.
        legs: ``(n_fwd, n_turn, n_bwd)`` pixel-frame counts.
        n_steps: Euler steps per chunk.
        wan_shift: Wan shift of the Euler grid; must match training.
        seed: Seed of the per-chunk initial noise.
        vae_enc: VAE encoder.
        vae_dec: VAE decoder.
        dtype: Compute dtype.
        device: Compute device.
        ctx_residual_t: Level stamped on the clean context (its content is not re-noised); one constant
            for the whole rollout, GT prefix included. Ignored under ``teacher_force``.
        prefill_frames: Frames per forward-leg cache-build call (:func:`prefill_boundaries`).
        teacher_force: Feed the GT past as clean context instead of the model's own generations, which
            isolates per-chunk quality from error accumulation.
        turn_in_memory: Put the turn leg in the memory prefix and generate only the backward leg. False
            generates turn+backward, the span ``eval_memory`` / ``eval_maze_generation`` score.
        context_window: Limit each chunk's clean context to this many latent frames plus the sink (None
            = the whole history); uses the compact per-chunk path, which recomputes keys from the window.
        rolling_cache: With ``context_window``, serve the window from a clean KV cache built at the
            model's own ``W`` instead.

    Returns:
        A dict with the decoded uint8 videos ``mem_gt`` / ``gen_gt`` / ``gen_pred``; the per-frame latent
        MSE ``pf_mse`` over the generated latent frames; ``gen_mask`` (the generated span's
        ``seen_mask`` codes on the decoded timeline, or None); ``px_trim`` (pixel frames dropped from
        the front) and the ``lt_mem`` / ``n_latent`` geometry.
    """
    N = model.chunk_n
    img = full["image"].to(device, dtype)  # (n_total, 3, H, W) 0-1 RGB
    seen = full.get("seen_mask", None)  # (n_total, h, w) uint8 visibility codes, or None
    # The turn is a pivot in place, not content to recall: inventing it would corrupt the context every
    # later chunk reads, so by default it joins the memory.
    n_mem = int(legs[0]) + (int(legs[1]) if turn_in_memory else 0)

    # Generation must start at a latent frame s with (s - 1) % N == 0. Trim the pixel front before
    # encoding, so the causal encode stays clean and only the latents farthest from the turn go.
    lt_mem = 1 + (n_mem - 1) // 4
    px_trim = 4 * ((lt_mem - 1) % N)
    img = img[px_trim:]
    if seen is not None:  # the mask rides the same front trim as the frames it labels
        seen = seen[px_trim:]

    n_mem -= px_trim
    lt_mem = 1 + (n_mem - 1) // 4  # (lt_mem - 1) % N == 0 now

    c2w = full["c2w"][px_trim:][None].to(device, torch.float32)
    c2w = rebase_c2w(c2w)  # rebase to the (new) frame 0; fp32 camera math
    K = full["K"][px_trim:][None].to(device, torch.float32)

    # Generation covers the latent frames [lt_mem, LT).
    full_lat = vae_encode(vae_enc, img[None]).to(dtype)  # (1, LT, 16, lH, lW)
    LT = full_lat.shape[1]
    mem = torch.zeros_like(full_lat)
    mem[:, :lt_mem] = full_lat[:, :lt_mem]

    # The rollout runs on the latent-rate cameras (each latent frame's causal owner).
    f = infer_fold(c2w.shape[1], LT)
    c2w_lat, K_lat = c2w[:, ::f][:, :LT], K[:, ::f][:, :LT]

    gnr = torch.Generator(device=device).manual_seed(seed)
    ts = apply_wan_shift(torch.linspace(1.0, 0.0, n_steps + 1, device=device), wan_shift)

    windowed = bool(context_window)
    # Three paths: full-history cache, windowed compact rebuild, windowed rolling cache.
    rolling = windowed and bool(rolling_cache)
    cache = None if (windowed and not rolling) else CleanKVCache()
    W_ctx = int(context_window) if windowed else 0
    # One stamp for the whole rollout: cached keys bake in the AdaLN modulation, so the forward prefill
    # must already carry the stamp later chunks use.
    stamp = float(ctx_residual_t) if (not teacher_force and ctx_residual_t > 0.0) else None
    hist = full_lat if teacher_force else mem  # clean-context source

    def _extend(upto: int) -> None:
        """Add the clean frames up to ``upto`` to the cache along the active cached path."""
        if rolling:
            extend_clean_cache_windowed(
                model, cache, hist, upto, c2w_lat, K_lat, W_ctx, CLEAN_STREAM, t_ctx_value=stamp
            )
        else:
            model.extend_clean_cache(cache, hist, upto, c2w_lat, K_lat, t_ctx_value=stamp)

    if cache is not None:
        with torch.autocast("cuda", dtype=dtype):
            for hi in prefill_boundaries(min(lt_mem, LT - N), N, prefill_frames):
                _extend(hi)

    for s in range(lt_mem, LT, N):
        f_hi = min(s + N, LT)

        if cache is not None:
            # The newly clean frames enter the cache once, before the Euler loop.
            with torch.autocast("cuda", dtype=dtype):
                _extend(min(s, LT - N))

        # The compact path rebuilds the context every chunk, so its stamp is a per-frame vector over the
        # frames the window holds.
        t_ctx = None
        if windowed and not rolling and stamp is not None:
            ctx_lo, ctx_hi = max(1, s - int(context_window)), min(s, LT - N)
            if ctx_hi > ctx_lo:
                t_ctx = torch.full((1, ctx_hi - ctx_lo), stamp, device=device, dtype=torch.float32)

        x = torch.randn(1, f_hi - s, *full_lat.shape[2:], device=device, dtype=torch.float32, generator=gnr)
        for i in range(n_steps):
            t_cur = float(ts[i])
            dt = t_cur - float(ts[i + 1])
            t_chunk = torch.full((1,), t_cur, device=device, dtype=torch.float32)

            with torch.autocast("cuda", dtype=dtype):
                if rolling:
                    v = generate_chunk_rolling(model, cache, x.to(dtype), c2w_lat, K_lat, t_chunk, s, W_ctx)
                elif windowed:
                    v = model.generate_chunk(hist, x.to(dtype), c2w_lat, K_lat, t_chunk, s, t_ctx=t_ctx)
                else:
                    v = model.generate_chunk_cached(cache, x.to(dtype), c2w_lat, K_lat, t_chunk, s)

            x = x - dt * v.float()  # Euler: dx/dt = v, integrate t_cur -> t_next

        mem[:, s:f_hi] = x.to(dtype)  # commit: later chunks read this as context

    pf_mse = (mem[0, lt_mem:].float() - full_lat[0, lt_mem:].float()).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()

    # Decode with the memory latents as causal context and slice at the memory pixel boundary, so
    # nothing decodes from a bare mid-sequence latent.
    n_mem_pix = 4 * (lt_mem - 1) + 1
    pred_vid = decode_uint8(mem, vae_dec)
    # GT is the raw clip: decode(encode(x)) would credit the model for the VAE's own error. The encoder
    # drops a (T_pix - 1) % 4 tail, so trim to the decoded length.
    gt_vid = decode_uint8(img[: pred_vid.shape[0]][None], None)

    return {
        "mem_gt": gt_vid[:n_mem_pix],
        "gen_gt": gt_vid[n_mem_pix:],
        "gen_pred": pred_vid[n_mem_pix:],
        "pf_mse": pf_mse,
        # Truncate to the decoded timeline before slicing at the memory boundary, or the mask drifts
        # off the frames it labels.
        "gen_mask": None if seen is None else seen[: gt_vid.shape[0]][n_mem_pix:],
        "px_trim": px_trim,
        "lt_mem": lt_mem,
        "n_latent": LT,
    }
