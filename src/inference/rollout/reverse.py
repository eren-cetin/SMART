"""Reverse-leg generation for a memory-holding DiT: prefill the memory with a GT prefix, generate the rest.

Used by the maze generation eval (``src.tasks.eval_maze_generation``) and its FLOP count (``src.flops``).
"""

from __future__ import annotations

import torch

from src.data.camera_geometry import rebase_c2w
from src.data.frames import infer_fold, pix_to_lat
from src.diffusion.wan_shift import apply_wan_shift
from src.model.chunkwise_attn.kv_cache import CleanKVCache
from src.model.memory.slot.coarse import ssm_coarse_chunk
from src.model.vae.vae_utils import vae_encode
from src.tasks.reversal_common import decode_uint8
from src.visualization.eval_videos import conf_to_video


@torch.no_grad()
def generate_reverse(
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
    size: int = 256,
    ctx_stamp: float = 0.0,
    freeze_memory: bool = False,
    write_policy: str = "always",
    novel_tau: float = 0.35,
    ctx_teacher_force: bool = False,
    generate_after_turn: bool = False,
    mem_translation_scale: float = 1.0,
) -> dict:
    """AR-generate the turn+backward legs from a forward-prefilled (and growing) memory.

    Trims the forward leg's front so generation starts on the DiT chunk grid, encodes the trimmed clip
    once and prefills the memory with the forward-owned latents. Each generated chunk is one chunk-causal
    draft (+ confidence) read from the current memory ``[0, s)``, ``n_steps`` Euler sharpening steps and
    a commit back into the memory, so later reads mix forward recall with generated content (deployment
    semantics). GT, draft and generation are decoded with the forward latents as causal context and
    sliced at the forward pixel boundary.

    Args:
        model: The memory-holding DiT.
        full: The episode's ``image`` / ``c2w`` / ``K`` (and optional ``seen_mask``) over all legs.
        legs: ``(n_fwd, n_turn, n_return)`` pixel-frame counts.
        n_steps: Euler steps per chunk.
        wan_shift: Wan shift of the Euler grid; must match training.
        seed: Seed of the per-chunk initial noise.
        vae_enc: VAE encoder.
        vae_dec: VAE decoder.
        dtype: Compute dtype.
        device: Compute device.
        size: Side of the confidence heatmap video.
        ctx_stamp: Level stamped on generated context frames (models trained with ``model.ctx_noise``);
            0 = off.
        freeze_memory: Keep the store at the forward leg; every draft is then pure recall.
        write_policy: ``always``, or ``novel``: a generated chunk enters the store only when its draft
            was not trusted (chunk-mean ``tau_c > novel_tau``). The DiT context gets every chunk either way.
        novel_tau: Trust threshold of the ``novel`` policy.
        ctx_teacher_force: Keep the DiT context window at GT (needs ``freeze_memory``).
        generate_after_turn: The turn leg joins the GT prefix (store and DiT context) and only the
            return leg is generated; ``fwd_gt`` / ``gen_*`` then split at the turn's end.
        mem_translation_scale: Divides the camera translations the memory sees (writes and reads), on
            top of its own ``cam_trans_scale``; the DiT keeps the unscaled cameras.

    Returns:
        A dict of decoded uint8 videos (``fwd_gt``, ``gen_gt``, ``gen_coarse``, ``gen_pred``,
        ``conf_vid``), per-frame curves over the generated frames (``pf_mse``, ``coarse_mse``,
        ``pf_conf``; conf entries are None without a conf head) and the rollout bookkeeping
        (``gen_mask``, ``px_trim``, ``conf_lat``, ``coarse_err_lat``, ``lat_var``, ``write_frac``).
    """
    N = model.chunk_n
    img = full["image"].to(device, dtype)  # (n_total, 3, H, W) 0-1 RGB
    seen = full.get("seen_mask", None)  # (n_total, h, w) uint8 visibility codes, or None
    # The GT prefix: the forward leg, plus the turn when generation starts after it. "fwd" below means
    # this prefix.
    n_fwd = int(legs[0]) + (int(legs[1]) if generate_after_turn else 0)

    # Generation must start at a latent frame s with (s - 1) % N == 0. Trim the pixel clip's front
    # before encoding, so the causal encode stays clean and only the forward latents farthest from the
    # turnaround are lost.
    lt_fwd = 1 + (n_fwd - 1) // 4
    px_trim = 4 * ((lt_fwd - 1) % N)
    img = img[px_trim:]
    if seen is not None:  # the mask rides the same front trim as the frames it labels
        seen = seen[px_trim:]

    n_fwd -= px_trim
    lt_fwd = 1 + (n_fwd - 1) // 4  # (lt_fwd - 1) % N == 0 now

    c2w = full["c2w"][px_trim:][None].to(device, torch.float32)
    c2w = rebase_c2w(c2w)  # rebase to the (new) frame 0; fp32 camera math
    K = full["K"][px_trim:][None].to(device, torch.float32)

    # Generation covers the latent frames [lt_fwd, LT).
    full_lat = vae_encode(vae_enc, img[None]).to(dtype)  # (1, LT, 16, lH, lW)
    LT = full_lat.shape[1]

    c2w_mem = c2w
    if mem_translation_scale != 1.0:
        c2w_mem = c2w.clone()
        c2w_mem[..., :3, 3] = c2w_mem[..., :3, 3] / mem_translation_scale

    def _draft(mem_frames: torch.Tensor, read: torch.Tensor, write_mask=None):
        """Chunk-causal coarse (+conf) read of ``read`` from the memory of ``mem_frames`` ``[0, s)``."""
        if write_mask is not None:
            return ssm_coarse_chunk(
                model.ssm, mem_frames, c2w_mem, K, read, return_conf=True, write_mask=write_mask
            )
        reader = getattr(model, "coarse_chunk", ssm_coarse_chunk)
        return reader(model.ssm, mem_frames, c2w_mem, K, read, return_conf=True)

    mem = torch.zeros_like(full_lat)
    mem[:, :lt_fwd] = full_lat[:, :lt_fwd]
    # With write-back `mem` is also the memory's store, so GT context would leak into the drafts.
    assert not ctx_teacher_force or freeze_memory, "ctx_teacher_force needs freeze_memory"
    gen = mem.clone() if ctx_teacher_force else mem  # scored buffer; the same tensor unless GT context
    coarse_buf = torch.zeros_like(full_lat)
    use_conf = bool(getattr(model.ssm, "use_conf_head", False))
    conf_buf = full_lat.new_ones(1, LT, *full_lat.shape[3:], dtype=torch.float32) if use_conf else None

    assert write_policy in ("always", "novel"), f"write_policy must be always | novel; got {write_policy!r}"
    gate_writes = write_policy == "novel" and not freeze_memory
    assert not gate_writes or use_conf, "write_policy=novel needs the memory conf head"
    write_mask = torch.ones(1, LT, dtype=torch.bool, device=device)  # forward leg + every ungated chunk
    n_written = n_gated = 0

    # The draft readers take the pixel-rate cameras, the DiT chunk forward their latent-rate fold (as in
    # ar_generate).
    f = infer_fold(c2w.shape[1], LT)
    c2w_lat, K_lat = c2w[:, ::f][:, :LT], K[:, ::f][:, :LT]

    gnr = torch.Generator(device=device).manual_seed(seed)
    ts = apply_wan_shift(torch.linspace(1.0, 0.0, n_steps + 1, device=device), wan_shift)

    # The clean-prefix KV cache is required under clean_stream="block_causal", where a clean key depends
    # on earlier clean chunks (the auto-enable rule of ar_generate).
    use_cache = getattr(model, "clean_stream", "self") != "self"
    if use_cache:
        assert hasattr(model, "generate_chunk_cached"), (
            f"{type(model).__name__} has no cached rollout path; it cannot serve "
            f"clean_stream={getattr(model, 'clean_stream', 'self')!r}"
        )

    cache = CleanKVCache() if use_cache else None
    ctx_draft = bool(getattr(model, "ctx_cond_draft", False))
    # The cache bakes each clean token's AdaLN modulation into its key, so it takes one stamp for the
    # whole rollout (GT prefix included), not the compact path's per-frame vector.
    cache_stamp = float(ctx_stamp) if (use_cache and ctx_stamp > 0) else None
    if use_cache and ctx_stamp > 0:
        print(f"[retrieval] ctx_stamp={ctx_stamp} applied uniformly under the KV cache (GT prefix included)")

    if use_cache and ctx_draft:
        # The model conditions its context on the draft, so the cached clean keys need drafts for the
        # forward-leg frames too. Read them chunk-causally, as training does; a full-context read would
        # leak future content.
        coarse_buf[:, 0] = full_lat[:, 0]
        for s0 in range(1, lt_fwd, N):
            hi0 = min(s0 + N, lt_fwd)
            c0, cf0 = _draft(mem[:, :s0], torch.arange(s0, hi0, device=device))
            coarse_buf[:, s0:hi0] = c0.to(dtype)
            if cf0 is not None:
                conf_buf[:, s0:hi0] = cf0.float()

    if freeze_memory:
        # Pure recall: read every reverse pose in one call from the forward-only memory (the reader needs
        # mem_latents == frames [0, read_frames[0])). The DiT still commits its chunks to `mem` below,
        # which is its own context window, not the store.
        all_read = torch.arange(lt_fwd, LT, device=device)
        c_all, cf_all = _draft(mem[:, :lt_fwd], all_read)
        coarse_buf[:, lt_fwd:] = c_all.to(dtype)
        if cf_all is not None:
            conf_buf[:, lt_fwd:] = cf_all.float()

    for s in range(lt_fwd, LT, N):
        f_hi = min(s + N, LT)
        read_frames = torch.arange(s, f_hi, device=device)

        # Chunk-causal draft (+ conf) from the current memory [0, s), which grows with the generations.
        conf_chunk = conf_buf[:, s:f_hi] if use_conf else None
        if not freeze_memory:
            coarse_k, conf_k = _draft(mem[:, :s], read_frames, write_mask[:, :s] if gate_writes else None)
            coarse_buf[:, s:f_hi] = coarse_k.to(dtype)
            conf_chunk = None
            if conf_k is not None:
                conf_buf[:, s:f_hi] = conf_k.float()
                conf_chunk = conf_buf[:, s:f_hi]

            if gate_writes:  # untrusted draft = new content: commit it; trusted = revisit: keep the store
                novel = bool(tau_of(model, conf_k.float()).mean() > novel_tau)
                write_mask[:, s:f_hi] = novel
                n_written += int(novel)
                n_gated += 1

        # Generated window frames get ctx_stamp; the GT prefix stays at 0.
        t_ctx = None
        if ctx_stamp > 0:
            ctx_lo, ctx_hi = max(1, s - model.window_w), min(s, LT - N)
            if ctx_hi > ctx_lo:
                fr = torch.arange(ctx_lo, ctx_hi, device=device)
                t_ctx = (fr >= lt_fwd).float()[None] * ctx_stamp

        # The newly clean frames enter the cache once, before the Euler loop; min(s, LT - N) is the cap
        # generate_chunk applies to its window's upper end.
        if cache is not None:
            with torch.autocast("cuda", dtype=dtype):
                model.extend_clean_cache(
                    cache,
                    mem,
                    min(s, LT - N),
                    c2w_lat,
                    K_lat,
                    t_ctx_value=cache_stamp,
                    coarse=coarse_buf if ctx_draft else None,
                    conf=conf_buf if ctx_draft else None,
                )

        x = torch.randn(1, f_hi - s, *full_lat.shape[2:], device=device, dtype=torch.float32, generator=gnr)
        for i in range(n_steps):
            t_cur = float(ts[i])
            dt = t_cur - float(ts[i + 1])

            t_chunk = torch.full((1,), t_cur, device=device)
            with torch.autocast("cuda", dtype=dtype):
                if cache is not None:
                    v = model.generate_chunk_cached(
                        cache,
                        coarse_buf[:, s:f_hi].to(dtype),
                        x.to(dtype),
                        c2w_lat,
                        K_lat,
                        t_chunk,
                        s,
                        conf_chunk=conf_chunk,
                    )
                else:
                    v = model.generate_chunk(
                        mem,
                        coarse_buf[:, s:f_hi].to(dtype),
                        x.to(dtype),
                        c2w_lat,
                        K_lat,
                        t_chunk,
                        s,
                        conf_chunk=conf_chunk,
                        t_ctx=t_ctx,
                    )

            x = x - dt * v.float()  # Euler: dx/dt = v, integrate t_cur -> t_next

        gen[:, s:f_hi] = x.to(dtype)  # commit (gen is mem unless ctx_teacher_force): later reads see it
        if ctx_teacher_force:
            mem[:, s:f_hi] = full_lat[:, s:f_hi]  # GT context for the next chunks; the store is frozen

    gt_gen = full_lat[0, lt_fwd:].float()
    pf_mse = (gen[0, lt_fwd:].float() - gt_gen).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()
    coarse_mse = (coarse_buf[0, lt_fwd:].float() - gt_gen).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()

    # Decode with the forward latents as causal context and slice at the forward pixel boundary, so
    # nothing decodes from a bare mid-sequence latent.
    n_fwd_pix = 4 * (lt_fwd - 1) + 1
    pred_vid = decode_uint8(gen, vae_dec)
    # GT is the raw clip, not its round trip: scoring against decode(encode(x)) would credit the model
    # for the VAE's own reconstruction error. The encoder drops a tail of (T_pix - 1) % 4 frames, so
    # trim to the decoded length.
    gt_vid = decode_uint8(img[: pred_vid.shape[0]][None], None)
    coarse_vid = decode_uint8(torch.cat([mem[:, :lt_fwd], coarse_buf[:, lt_fwd:]], dim=1), vae_dec)

    conf_vid = pf_conf = None
    if use_conf:  # latent-rate conf -> the decoded turn+backward pixel timeline (causal owners)
        idx = pix_to_lat(gt_vid.shape[0], LT)[n_fwd_pix:]
        cexp = conf_buf[0][torch.as_tensor(idx, device=conf_buf.device)]  # (n_gen_pix, H, W)
        conf_vid = conf_to_video(cexp, size)
        pf_conf = cexp.float().mean(dim=(1, 2)).cpu().numpy()

    return {
        "fwd_gt": gt_vid[:n_fwd_pix],
        "gen_gt": gt_vid[n_fwd_pix:],
        "gen_coarse": coarse_vid[n_fwd_pix:],
        "gen_pred": pred_vid[n_fwd_pix:],
        "pf_mse": pf_mse,
        "coarse_mse": coarse_mse,
        "conf_vid": conf_vid,
        "pf_conf": pf_conf,
        # Truncate to the decoded timeline before slicing at the forward boundary, or the mask drifts
        # off the frames it labels.
        "gen_mask": None if seen is None else seen[: gt_vid.shape[0]][n_fwd_pix:],
        "px_trim": px_trim,
        "conf_lat": None if conf_buf is None else conf_buf[0, lt_fwd:].float().cpu().numpy(),
        "coarse_err_lat": (coarse_buf[0, lt_fwd:].float() - gt_gen).pow(2).mean(dim=1).cpu().numpy(),
        "lat_var": float(full_lat.float().var()),
        "write_frac": None if not gate_writes else n_written / max(1, n_gated),
    }


def return_only_offsets(legs, px_trim: int, n_fwd_pix: int) -> tuple[int, int]:
    """Return the ``(pixel, latent)`` offsets into the scored span that drop the in-place turn leg.

    The scored span starts at the GT prefix's latent boundary ``n_fwd_pix``: first any prefix frames past
    that boundary, then the turn leg (none of it under ``generate_after_turn``; the arithmetic is the
    same). The latent offset drops every latent frame that owns a turn pixel, so the latent and pixel
    families score the same span.

    Args:
        legs: ``(n_fwd, n_turn, n_return)`` of the untrimmed clip.
        px_trim: Pixel frames cut off the front for chunk-grid alignment.
        n_fwd_pix: Forward pixel frames kept as context (``len(out["fwd_gt"])``).
    """
    px0 = (int(legs[0]) - int(px_trim) - n_fwd_pix) + int(legs[1])
    first = n_fwd_pix + px0  # first return pixel on the decoded timeline
    owner = (first + 3) // 4  # its causal latent frame (pix_to_lat)
    start = owner if 4 * owner - 3 >= first else owner + 1
    return px0, start - (n_fwd_pix + 3) // 4


def tau_of(model, conf: torch.Tensor) -> torch.Tensor:
    """Return the memory's calibrated trust label ``sqrt(alpha / conf)`` for the write gate.

    Not ``model.conf_to_tau``, the DiT's own label map (normalized by the largest error the head can
    express): the gate asks how much the memory trusts its own draft, on the ``sqrt(alpha / conf)`` scale.
    """
    alpha = float(getattr(model, "conf_alpha", 0.2))
    tau_max = float(getattr(model, "conf_tau_max", 0.8))
    return (alpha / conf.float()).sqrt().clamp(0.0, tau_max)
