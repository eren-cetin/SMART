"""Chunk-boundary reads of a frozen :class:`SlotMemory`: the DiT's coarse drafts.

"Coarse" names the memory's draft of a frame: the latents it reads back for that frame's camera. A
generation chunk ``[s, s+N)`` is drafted from the slot memory of frames ``[0, s)`` only, the same boundary
read the rollout performs, so no future content leaks into a draft. Per layer: write the teacher-forced
content of ``[0, s)`` into the store (``fused_recurrent_gsa`` with ``output_final_state``), then read the
chunk's target poses from that boundary state write-free (``s = g = 0``, so the store is untouched and the
read is order-independent), composing through :meth:`SlotLayer.read_from_state`. Frame 0 is the given
condition and is copied, never predicted.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
import torch.nn.functional as F
from einops import rearrange
from fla.ops.gsa import chunk_gsa, fused_recurrent_gsa
from torch import Tensor

from src.data.frames import address_fold, infer_fold
from src.model.embeddings.gta import se3_value_reps, to_token_reps, warp_key_or_value


class BoundarySide(NamedTuple):
    """Write side of a boundary read: memory frames ``[0, s)`` plus camera-only addresses up to ``f_hi``.

    Attributes:
        s: Boundary; the memory covers frames ``[0, s)``.
        f_hi: Exclusive end of the read range.
        read_frames: The read frame indices ``[s, f_hi)``.
        addr: Addresses over ``[0, f_hi)``.
        content: Content tokens over ``[0, f_hi)``; past ``s`` it is zero padding that is never written.
        tpf: Tokens per frame.
        c2w_lat: Latent-rate cameras over the same frames.
        K_lat: Latent-rate intrinsics over the same frames.
    """

    s: int
    f_hi: int
    read_frames: Tensor
    addr: Tensor
    content: Tensor
    tpf: int
    c2w_lat: Tensor
    K_lat: Tensor


def boundary_write_side(
    model, mem_latents: Tensor, c2w: Tensor, K: Tensor, read_frames: Tensor
) -> BoundarySide:
    """Build the write side for a boundary read of ``read_frames`` from the memory of ``mem_latents``.

    ``read_frames`` must be the contiguous range ``[s, f_hi)`` starting at the memory's end: the queries
    are sliced by ``s`` while the temporal-RoPE indices come from ``read_frames``, so a gapped range would
    mis-pair them or let a target read its own write. The pixel-rate cameras are sliced to the horizon
    owning latent frames ``[0, f_hi)`` with the model's address fold (1 for pixel space and stride-1
    latents, 4 under the Wan temporal fold).
    """
    device = mem_latents.device
    B, s = mem_latents.shape[:2]
    read_frames = read_frames.to(device=device, dtype=torch.long)
    f_hi = int(read_frames[-1]) + 1
    assert torch.equal(read_frames, torch.arange(s, f_hi, device=device)), (
        f"read_frames must be the contiguous range [{s}, {f_hi}), got {read_frames.tolist()}"
    )
    c2w = c2w.float()
    K = K.float()
    pad = mem_latents.new_zeros(B, f_hi - s, *mem_latents.shape[2:])
    lat_pad = torch.cat([mem_latents, pad], dim=1)  # (B, f_hi, C, H, W)
    f = address_fold(model)
    pix_hi = f * (f_hi - 1) + 1
    addr, content, tpf, c2w_lat = _read_addresses_and_content(model, lat_pad, c2w[:, :pix_hi], K[:, :pix_hi])
    K_lat = K[:, :pix_hi][:, ::f][:, :f_hi]  # latent-rate intrinsics paired with c2w_lat

    return BoundarySide(s, f_hi, read_frames, addr, content, tpf, c2w_lat, K_lat)


def _read_addresses_and_content(ssm, latents: Tensor, c2w: Tensor, K: Tensor):
    """Return the memory's write side ``(addr, content, tpf, c2w_lat)`` via ``build_write_side``.

    ``c2w`` is pixel-rate ``(B, PT, 4, 4)``; callers must use the returned latent-rate ``c2w_lat`` for the
    SE(3) representations and the seed.
    """
    # SMART_ADDR_FRAME_CHUNK=<n> (evaluation only): build the write side in windows of n latent frames so
    # the encoder and poolers never see a long clip at once. Each window is prefixed with the previous
    # owner frame (the encoder's receptive field is one fold group) and that first output is dropped.
    chunk = int(os.environ.get("SMART_ADDR_FRAME_CHUNK", "0") or 0)
    T = latents.shape[1]
    if chunk <= 0 or T <= chunk:
        return ssm.build_write_side(latents, c2w, K)
    f = infer_fold(c2w.shape[1], T)
    addrs, contents, cams, tpf, a = [], [], [], None, 0
    while a < T:
        b = min(a + chunk, T)
        lo = a if a == 0 else a - 1
        addr_c, content_c, tpf, c2w_c = ssm.build_write_side(
            latents[:, lo:b], c2w[:, f * lo : f * (b - 1) + 1], K[:, f * lo : f * (b - 1) + 1]
        )
        skip = 0 if a == 0 else 1
        addrs.append(addr_c[:, skip:])
        contents.append(content_c[:, skip:])
        cams.append(c2w_c[:, skip:])
        a = b
    return torch.cat(addrs, 1), torch.cat(contents, 1), tpf, torch.cat(cams, 1)


def _layer_write_tensors(
    blk,
    content_frame: Tensor,
    addr_k_frame: Tensor,
    k_time: Tensor | None,
    rep_write_tok: Tensor | None = None,
    debug: dict | None = None,
    route_cells: Tensor | None = None,
    pose_write_tok: Tensor | None = None,
):
    """Return one layer's GSA write tensors ``(k, v, s, g)`` for the given frames, in the value dtype.

    Mirrors the write side of :meth:`SlotLayer.forward` (key, temporal RoPE by write frame, value,
    routing, gate, decay), so the state this feeds is the state the model would build. ``debug`` is
    filled by the layer's ``_route`` / ``_slot_gates`` plus the ``k`` / ``v`` fed to the kernel.
    """
    H = blk.num_heads
    k, addr_k_flat = blk._build_write_key(addr_k_frame, content_frame, rep_write_tok)

    if blk.temporal_rope_dim > 0 and k_time is not None:
        k = blk.rope1d(k, k_time)

    v = rearrange(blk.v_proj(content_frame), "b s (h d) -> b s h d", h=H)
    if blk.v_silu:
        v = F.silu(v)

    if getattr(blk, "gta_value_warp", False) and rep_write_tok is not None:
        v = warp_key_or_value(v, rep_write_tok, blk.trans_coeff, blk.gta_se3_dim)

    if getattr(blk, "value_pose_channels", 0) > 0 and pose_write_tok is not None:  # the writer's camera
        pc = blk.value_pose_channels
        v = torch.cat([v[..., :-pc], pose_write_tok.to(v.dtype)[:, :, None, :].expand(-1, -1, H, -1)], dim=-1)

    if getattr(blk, "gta_qk_warp", False) and rep_write_tok is not None:  # read_from_state warps the query
        k = warp_key_or_value(k, rep_write_tok, blk.trans_coeff, blk.gta_se3_dim)

    s_multihot = blk._route(addr_k_flat, debug=debug, route_cells=route_cells)
    s, g = blk._slot_gates(content_frame, s_multihot, debug=debug)

    tdt = v.dtype
    if debug is not None:  # the exact write key/value fed to the GSA kernel
        debug["k"] = k.to(tdt).detach()
        debug["v"] = v.detach()

    return k.to(tdt), v.to(tdt), s.to(tdt), g.to(tdt)


def ssm_coarse_latents(
    ssm,
    latents: Tensor,
    c2w: Tensor,
    K: Tensor,
    chunk_n: int,
    grad: bool = False,
    return_conf: bool = False,
) -> Tensor | tuple[Tensor, Tensor | None]:
    """Return the per-frame chunk-causal coarse latents ``(B, T, C, H, W)``: the DiT's training draft.

    Chunk ``[s, s+N)`` (``s = 1 + t*N``) is read write-free from the slot state of the teacher-forced frames
    ``[0, s)``, so a draft is invariant to the latents at or past ``s``. Each layer's state is carried
    across chunk boundaries (one write pass per layer). Frame 0 is the clean ground-truth copy.

    Args:
        ssm: The :class:`SlotMemory`.
        latents: ``(B, T, C, H, W)`` clean ground-truth latents teacher-forced into the write stream.
        c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world.
        K: ``(B, PT, 3, 3)`` intrinsics.
        chunk_n: Frames per generation chunk (``N``).
        grad: Run with gradients instead of the default ``no_grad``.
        return_conf: Also return the per-pixel confidence ``(B, T, H, W)`` (frame 0 padded with
            ``conf = 1``; None for models without ``conf_head``).

    Returns:
        ``(B, T, C, H, W)`` coarse latents; with ``return_conf``, ``(coarse, conf)``.
    """
    # The write tensors below share one content across layers, so hier_write is unsupported.
    assert not getattr(ssm, "hier_write", False), "ssm_coarse_latents does not support hier_write yet"
    with torch.set_grad_enabled(grad):
        device = latents.device
        B, T = latents.shape[:2]
        N = int(chunk_n)

        c2w = c2w.float()  # camera math in fp32; the model casts to its dtype
        K = K.float()

        # c2w becomes the latent-rate owner cameras (equal to the input when there is no temporal fold).
        f_lat = infer_fold(K.shape[1], T)
        K_lat = K[:, ::f_lat][:, :T]
        addr, content, tpf, c2w = _read_addresses_and_content(ssm, latents, c2w, K)
        # addr: (B, T, tpf, H, d); content: (B, T, tpf, dim)

        # GTA SE(3) matrices: canonicalize the write key/value, re-pose the read output and seed per target.
        rep_write_tok_full = rep_r_frame = None
        if ssm.gta_value_warp or ssm.gta_qk_warp:
            rep_w_frame, rep_r_frame = se3_value_reps(c2w)  # (B, T, 4, 4) each
            rep_write_tok_full = to_token_reps(rep_w_frame, tpf)

        # Frame 0 stays a zero placeholder; frames [1, T) get the boundary read.
        read_feat = content.new_zeros(B, T, ssm.ppf, ssm.dim)  # (B, T, ppf, dim) post-detok width

        num_chunks = (T - 1 + N - 1) // N

        # The write tensors are per token and chunk-independent: computed once, sliced as the boundary advances.
        content_w_full = rearrange(content, "b t p d -> b (t p) d")  # (B, T*tpf, dim)
        addr_k_w_full = rearrange(addr, "b t p h d -> b (t p) h d")  # (B, T*tpf, H, d)

        if ssm.temporal_rope:
            k_time_full = torch.arange(T, device=device).repeat_interleave(tpf)[None].expand(B, -1)
        else:
            k_time_full = None

        write_tensors = [
            _layer_write_tensors(
                blk,
                content_w_full,
                addr_k_w_full,
                k_time_full,
                rep_write_tok_full,
                route_cells=ssm.route_cells(c2w, tpf, li),
                pose_write_tok=ssm.pose_write_tokens(c2w, tpf),
            )
            for li, blk in enumerate(ssm.blocks)
        ]

        # Per-layer boundary state, carried across chunks: a carried state equals a from-scratch scan of
        # [0, s) (same recurrence, same order) and the write-free read leaves it untouched.
        states = [None] * len(ssm.blocks)
        boundary = 0  # write frames already folded into `states`

        for t in range(num_chunks):
            s = 1 + t * N
            f_hi = min(s + N, T)
            read_frames = list(range(s, f_hi))
            n_read = len(read_frames)
            if n_read == 0:
                continue

            read_idx = torch.tensor(read_frames, device=device, dtype=torch.long)
            addr_q_t = rearrange(addr[:, read_idx], "b r p h d -> b (r p) h d")  # (B, n_read*tpf, H, d)
            rep_read_tok_t = to_token_reps(rep_r_frame[:, read_idx], tpf) if rep_r_frame is not None else None
            hidden = ssm._seed(addr_q_t, rep_read_tok_t)  # (B, n_read*tpf, dim)
            q_time = read_idx.repeat_interleave(tpf)[None].expand(B, -1) if ssm.temporal_rope else None

            # Write phase: advance each layer's state over the new frames [boundary, s) in one scan.
            wsl = slice(boundary * tpf, s * tpf)
            for li, blk in enumerate(ssm.blocks):
                k_w, v_w, sw, gw = write_tensors[li]
                if s > boundary:
                    k_sl = k_w[:, wsl]
                    _, states[li] = fused_recurrent_gsa(
                        q=k_sl,
                        k=k_sl,
                        v=v_w[:, wsl],
                        s=sw[:, wsl],
                        g=gw[:, wsl],
                        scale=blk.scale,
                        initial_state=states[li],
                        output_final_state=True,
                    )

                # Write-free read of the chunk's poses from the boundary state.
                hidden = blk.read_from_state(
                    hidden, addr_q_t, q_time, states[li], use_chunk=True, rep_read_tok=rep_read_tok_t, tpf=tpf
                )

            boundary = s

            reads = rearrange(hidden, "b (r p) d -> b r p d", r=n_read)
            if ssm.pool_K is not None:
                reads = ssm.detok(
                    reads,
                    ssm._detok_pose(addr_q_t, n_read),
                    ssm._detok_rays(c2w[:, read_idx], K_lat[:, read_idx]),
                )  # (B, n_read, ppf, dim)

            read_feat[:, read_idx] = reads

        feat_flat = rearrange(read_feat, "b t p d -> b (t p) d")
        tokens = ssm.head(feat_flat)  # (B, T*ppf, C*ph*pw)
        coarse = ssm._unpatchify(tokens, n_q=T)  # (B, T, C, H, W)

        coarse = coarse.clone()
        coarse[:, 0] = latents[:, 0].to(coarse.dtype)  # frame 0 = the given condition
        if not return_conf:
            return coarse

        conf = None
        if getattr(ssm, "use_conf_head", False):
            conf = ssm._conf_map(feat_flat, T)
            conf[:, 0] = 1.0

        return coarse, conf


def ssm_coarse_chunk(
    ssm,
    mem_latents: Tensor,
    c2w: Tensor,
    K: Tensor,
    read_frames: Tensor,
    grad: bool = False,
    return_conf: bool = False,
    debug: dict | None = None,
    write_mask: Tensor | None = None,
    use_chunk: bool = False,
) -> Tensor | tuple[Tensor, Tensor | None]:
    """Return coarse latents for ``read_frames``, boundary-read from a memory over frames ``[0, s)``.

    The rollout counterpart of :func:`ssm_coarse_latents`: write the supplied ``mem_latents`` (the
    generation so far) into the store, then read the target poses write-free from that boundary state.
    The addresses come from the known camera trajectory, so the frames need not exist yet.

    Args:
        ssm: The frozen :class:`SlotMemory`.
        mem_latents: ``(B, s, C, H, W)`` memory frames ``[0, s)``.
        c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world (full trajectory).
        K: ``(B, PT, 3, 3)`` intrinsics (full trajectory).
        read_frames: 1-D long tensor; must be the contiguous range ``[s, f_hi)``.
        grad: Run with gradients instead of the default ``no_grad``.
        return_conf: Also return the per-pixel confidence ``(B, n_read, H, W)``.
        debug: Diagnostics only. Records ``tpf``, per layer ``debug["layers"][li] = {"write", "read"}``
            and ``debug["boundary_states"][li]``, the frozen ``(hk, hv)`` each read queries.
        write_mask: ``(B, s)`` bool; ``False`` frames get ``s = g = 0`` in every layer (neither written nor
            decaying), so a rollout can keep a frame in the DiT context without committing it to the store.
        use_chunk: Use the parallel ``chunk_gsa`` for the write scan and the read instead of
            ``fused_recurrent_gsa``; much faster, not bit-equal.

    Returns:
        ``(B, n_read, C, H, W)`` coarse latents; with ``return_conf``, ``(coarse, conf)``.
    """
    assert not getattr(ssm, "hier_write", False), "ssm_coarse_chunk does not support hier_write yet"
    with torch.set_grad_enabled(grad):
        device = mem_latents.device
        B = mem_latents.shape[0]
        side = boundary_write_side(ssm, mem_latents, c2w, K, read_frames)
        s, f_hi, read_frames, addr, content, tpf, c2w_lat, K_lat = side
        n_read = f_hi - s

        content_w = rearrange(content[:, :s], "b t p d -> b (t p) d")  # (B, s*tpf, dim)
        addr_k_w = rearrange(addr[:, :s], "b t p h d -> b (t p) h d")  # (B, s*tpf, H, d)
        addr_q = rearrange(addr[:, s:f_hi], "b t p h d -> b (t p) h d")  # (B, n_read*tpf, H, d)

        rep_write_tok = rep_read_tok = None
        if ssm.gta_value_warp or ssm.gta_qk_warp:
            rep_w_frame, rep_r_frame = se3_value_reps(c2w_lat)  # (B, f_hi, 4, 4) each
            rep_write_tok = to_token_reps(rep_w_frame[:, :s], tpf)  # write frames [0, s)
            rep_read_tok = to_token_reps(rep_r_frame[:, s:f_hi], tpf)  # read frames [s, f_hi)

        if ssm.temporal_rope:
            k_time = torch.arange(s, device=device).repeat_interleave(tpf)[None].expand(B, -1)
            q_time = read_frames.repeat_interleave(tpf)[None].expand(B, -1)
        else:
            k_time = q_time = None

        hidden = ssm._seed(addr_q, rep_read_tok)

        wm_tok = None
        if write_mask is not None:
            assert write_mask.shape == (B, s), (
                f"write_mask must be (B, s)=({B}, {s}); got {tuple(write_mask.shape)}"
            )
            wm_tok = write_mask.to(device).repeat_interleave(tpf, dim=1)[:, :, None, None]  # (B, s*tpf, 1, 1)

        if debug is not None:
            debug["tpf"] = tpf
            debug["layers"] = {li: {"write": {}, "read": {}} for li in range(len(ssm.blocks))}
            debug["boundary_states"] = {}

        for li, blk in enumerate(ssm.blocks):
            dbg_l = debug["layers"][li] if debug is not None else None
            k_w, v_w, sw, gw = _layer_write_tensors(
                blk,
                content_w,
                addr_k_w,
                k_time,
                rep_write_tok,
                debug=dbg_l["write"] if dbg_l else None,
                route_cells=ssm.route_cells(c2w_lat[:, :s], tpf, li),
                pose_write_tok=ssm.pose_write_tokens(c2w_lat[:, :s], tpf),
            )
            if wm_tok is not None:  # masked frames: no write (s = 0) and no decay (g = 0)
                sw = sw * wm_tok.to(sw.dtype)
                gw = gw * wm_tok.to(gw.dtype)

            # One scan per prefill.
            gsa_write = chunk_gsa if use_chunk else fused_recurrent_gsa
            _, state = gsa_write(
                q=k_w,
                k=k_w,
                v=v_w,
                s=sw,
                g=gw,
                scale=blk.scale,
                initial_state=None,
                output_final_state=True,
            )
            if debug is not None:
                debug["boundary_states"][li] = tuple(t.detach() for t in state)

            hidden = blk.read_from_state(
                hidden,
                addr_q,
                q_time,
                state,
                use_chunk=use_chunk,
                rep_read_tok=rep_read_tok,
                tpf=tpf,
                debug=dbg_l["read"] if dbg_l else None,
            )

        coarse, conf = ssm._readout(
            hidden,
            n_read,
            ssm._detok_pose(addr_q, n_read),
            ssm._detok_rays(c2w_lat[:, s:f_hi], K_lat[:, s:f_hi]),
        )
        return (coarse, conf) if return_conf else coarse


def ssm_coarse_full_context(
    ssm,
    latents: Tensor,
    c2w: Tensor,
    K: Tensor,
    grad: bool = False,
    use_chunk: bool = False,
    return_conf: bool = False,
) -> Tensor | tuple[Tensor, Tensor | None]:
    """Return per-frame coarse latents read from the memory of the whole clip (non-causal).

    Write the whole clip ``[0, T)`` into the store, then read every frame ``[1, T)`` from that final state
    write-free. The memory holds the target's own write and every future frame, so this is an oracle
    upper bound against the causal :func:`ssm_coarse_latents`, not a usable generator.

    Args:
        ssm: The frozen :class:`SlotMemory`.
        latents: ``(B, T, C, H, W)`` clean ground-truth latents teacher-forced into the write stream.
        c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world.
        K: ``(B, PT, 3, 3)`` intrinsics.
        grad: Run with gradients instead of the default ``no_grad``.
        use_chunk: Parallel ``chunk_gsa``; rounds the fp32 state to bf16, so faster but not bit-equal.
        return_conf: Also return the per-pixel confidence ``(B, T, H, W)`` (frame 0 padded with
            ``conf = 1``; None for models without ``conf_head``).

    Returns:
        ``(B, T, C, H, W)`` coarse latents; frame 0 is the clean ground-truth copy. With ``return_conf``,
        ``(coarse, conf)``.
    """
    with torch.set_grad_enabled(grad):
        device = latents.device
        B, T = latents.shape[:2]
        c2w = c2w.float()
        K = K.float()

        read_idx = torch.arange(1, T, device=device)
        n_read = int(read_idx.numel())
        f_lat = infer_fold(K.shape[1], T)
        K_lat = K[:, ::f_lat][:, :T]
        addr, content, tpf, c2w = _read_addresses_and_content(ssm, latents, c2w, K)
        addr_q = rearrange(addr[:, read_idx], "b r p h d -> b (r p) h d")  # (B, (T-1)*tpf, H, d)
        content_w = rearrange(content, "b t p d -> b (t p) d")  # (B, T*tpf, dim)
        addr_k_w = rearrange(addr, "b t p h d -> b (t p) h d")  # (B, T*tpf, H, d)

        q_time = read_idx.repeat_interleave(tpf)[None].expand(B, -1) if ssm.temporal_rope else None

        k_time = None
        if ssm.temporal_rope:
            k_time = torch.arange(T, device=device).repeat_interleave(tpf)[None].expand(B, -1)

        rep_write_tok_w = rep_read_tok = rep_own_tok = None
        hier = bool(getattr(ssm, "hier_write", False))

        if getattr(ssm, "gta_value_warp", False) or getattr(ssm, "gta_qk_warp", False):
            rep_w_frame, rep_r_frame = se3_value_reps(c2w)
            rep_write_tok_w = to_token_reps(rep_w_frame, tpf)  # write frames [0, T)
            rep_read_tok = to_token_reps(rep_r_frame[:, read_idx], tpf)  # read frames [1, T)
            if hier:  # own-frame matrices for the hierarchical own-pose read
                rep_own_tok = to_token_reps(rep_r_frame, tpf)

        hidden = ssm._seed(addr_q, rep_read_tok)  # (B, (T-1)*tpf, dim)

        gsa_write = chunk_gsa if use_chunk else fused_recurrent_gsa
        for li, blk in enumerate(ssm.blocks):
            k_w, v_w, sw, gw = _layer_write_tensors(
                blk,
                content_w,
                addr_k_w,
                k_time,
                rep_write_tok_w,
                route_cells=ssm.route_cells(c2w, tpf, li),
                pose_write_tok=ssm.pose_write_tokens(c2w, tpf),
            )
            # Write the whole clip (under hier_write the same scan also does the own-pose read).
            if blk.hier_write:
                o_own, full_state = blk._hier_own_read(
                    k_w,
                    v_w,
                    sw,
                    gw,
                    addr_k_w,
                    k_time,
                    rep_own_tok,
                    tpf,
                    output_final_state=True,
                    use_chunk=use_chunk,
                )
                content_w = blk._hier_content_update(content_w, o_own, rep_own_tok)
            else:
                _, full_state = gsa_write(
                    q=k_w,
                    k=k_w,
                    v=v_w,
                    s=sw,
                    g=gw,
                    scale=blk.scale,
                    initial_state=None,
                    output_final_state=True,
                )

            hidden = blk.read_from_state(
                hidden, addr_q, q_time, full_state, use_chunk=use_chunk, rep_read_tok=rep_read_tok, tpf=tpf
            )

        coarse_gen, cg = ssm._readout(
            hidden,
            n_read,
            ssm._detok_pose(addr_q, n_read),
            ssm._detok_rays(c2w[:, read_idx], K_lat[:, read_idx]),
        )  # frames [1, T)
        coarse = torch.cat([latents[:, 0:1].to(coarse_gen.dtype), coarse_gen], dim=1)
        if not return_conf:
            return coarse

        conf = None if cg is None else torch.cat([torch.ones_like(cg[:, :1]), cg], dim=1)  # frame 0 is given
        return coarse, conf


class CoarseRoller:
    """Incremental boundary reads: carry the slot store instead of re-prefilling ``[0, s)`` per chunk.

    Equivalent to :func:`ssm_coarse_chunk` (which re-scans ``[0, s)`` per call, O(T^2)) at O(T): the GSA
    recurrence is causal and every layer's write side comes from the same ``build_write_side`` output.
    Call :meth:`hoist` first to encode the whole episode's addresses once; it is required under the 4x Wan
    fold and recommended otherwise (a per-chunk encode differs numerically).

    Args:
        ssm: The frozen :class:`SlotMemory`.
        use_chunk: Use ``chunk_gsa`` for the write scan instead of ``fused_recurrent_gsa``.
    """

    def __init__(self, ssm, use_chunk: bool = False):
        assert not getattr(ssm, "hier_write", False), "CoarseRoller does not support hier_write"
        self.f = address_fold(ssm)  # f > 1 needs hoist()
        # A window-relative position tag would label every incremental chunk as frames 0..G-1.
        assert not getattr(ssm, "use_pos_t", False), (
            "CoarseRoller needs use_pos_t=false (window-relative tag)"
        )
        self.ssm = ssm
        self.use_chunk = use_chunk
        self.state: list = [None] * len(ssm.blocks)
        self.s = 0  # frames written into the store so far
        # Set by hoist(): whole-episode addresses, owner cameras and intrinsics, sliced per chunk.
        self.h_addr = self.h_c2w_lat = self.h_K_lat = None
        self.tpf = None

    @torch.no_grad()
    def hoist(self, c2w: Tensor, K: Tensor, block: int = 256) -> None:
        """Encode the whole episode's addresses once; ``advance`` / ``read`` then slice them.

        Addresses depend on cameras only, so the future frames' addresses exist before their content.
        Encoded in fixed ``block``-frame windows so every episode uses the same kernel shapes.
        """
        ssm = self.ssm
        assert getattr(ssm, "plucker_encoder", False), "hoist() mirrors the plucker_encoder content path"
        assert not getattr(ssm, "plucker_value", False), "hoist(): plucker_value content not mirrored"
        assert not getattr(ssm, "pool_token_dropout", False), "hoist(): pool_token_dropout not mirrored"
        B, T = c2w.shape[:2]
        if self.f > 1:
            # Folded grid: one causal encode of the whole trajectory from frame 0, the left edge every
            # ssm_coarse_chunk prefix encode has, so each latent frame's address matches.
            T_lat = (T - 1) // self.f + 1
            pix = self.f * (T_lat - 1) + 1
            zeros = c2w.new_zeros(B, T_lat, ssm.latent_ch, *self._grid()).to(self._dtype())
            addr, _, tpf, c2w_lat = _read_addresses_and_content(
                ssm, zeros, c2w[:, :pix].float(), K[:, :pix].float()
            )
            self.h_addr, self.h_c2w_lat, self.tpf = addr, c2w_lat, tpf
            self.h_K_lat = K[:, :pix][:, :: self.f][:, :T_lat].float()
            return

        addrs, cams = [], []
        for a in range(0, T, block):
            b = min(T, a + block)
            zeros = c2w.new_zeros(B, b - a, ssm.latent_ch, *self._grid()).to(self._dtype())
            addr, _, tpf, c2w_lat = _read_addresses_and_content(
                ssm, zeros, c2w[:, a:b].float(), K[:, a:b].float()
            )
            addrs.append(addr)
            cams.append(c2w_lat)
        self.h_addr, self.h_c2w_lat, self.tpf = torch.cat(addrs, 1), torch.cat(cams, 1), tpf
        self.h_K_lat = K.float()

    def _content(self, lat_new: Tensor) -> Tensor:
        """Return content tokens for new frames, as the ``plucker_encoder`` branch of ``build_write_side``."""
        ssm = self.ssm
        content_tf = rearrange(ssm._content(lat_new), "b (t p) d -> b t p d", t=lat_new.shape[1])
        return ssm._ckpt_tok(ssm.pooler, content_tf)  # (B, t, K, dim)

    @torch.no_grad()
    def advance(self, lat_new: Tensor, c2w: Tensor, K: Tensor) -> None:
        """Write the next ``lat_new.shape[1]`` frames onto the carried state.

        Args:
            lat_new: ``(B, n_new, C, H, W)`` clean content for absolute frames ``[s, s + n_new)``.
            c2w: ``(B, T, 4, 4)`` frame-0-rebased cameras for the whole episode; sliced internally.
            K: ``(B, T, 3, 3)`` intrinsics for the whole episode.
        """
        ssm = self.ssm
        n_new = int(lat_new.shape[1])
        if n_new == 0:
            return

        assert self.f == 1 or self.h_addr is not None, f"a {self.f}x-folded address grid needs hoist() first"
        lo, hi = self.s, self.s + n_new
        if self.h_addr is not None:
            addr, c2w_lat, tpf = self.h_addr[:, lo:hi], self.h_c2w_lat[:, lo:hi], self.tpf
            content = self._content(lat_new)
        else:
            addr, content, tpf, c2w_lat = _read_addresses_and_content(
                ssm, lat_new, c2w[:, lo:hi].float(), K[:, lo:hi].float()
            )
        content_w = rearrange(content, "b t p d -> b (t p) d")
        addr_k_w = rearrange(addr, "b t p h d -> b (t p) h d")

        rep_write_tok = None
        if ssm.gta_value_warp or ssm.gta_qk_warp:
            rep_w_frame, _ = se3_value_reps(c2w_lat)
            rep_write_tok = to_token_reps(rep_w_frame, tpf)
        # Absolute frame indices: the RoPE phase must match a full-length prefill, not restart at 0.
        k_time = None
        if ssm.temporal_rope:
            B = lat_new.shape[0]
            k_time = torch.arange(lo, hi, device=lat_new.device).repeat_interleave(tpf)[None].expand(B, -1)

        gsa_write = chunk_gsa if self.use_chunk else fused_recurrent_gsa
        for li, blk in enumerate(ssm.blocks):
            k_w, v_w, sw, gw = _layer_write_tensors(
                blk,
                content_w,
                addr_k_w,
                k_time,
                rep_write_tok,
                route_cells=ssm.route_cells(c2w_lat, tpf, li),
                pose_write_tok=ssm.pose_write_tokens(c2w_lat, tpf),
            )
            _, self.state[li] = gsa_write(
                q=k_w,
                k=k_w,
                v=v_w,
                s=sw,
                g=gw,
                scale=blk.scale,
                initial_state=self.state[li],
                output_final_state=True,
            )
        self.s = hi

    @torch.no_grad()
    def read(self, n_read: int, c2w: Tensor, K: Tensor, return_conf: bool = False):
        """Read the ``n_read`` frames at the current boundary ``[s, s + n_read)`` write-free.

        The queried frames need not exist: only their cameras are used. Returns the same ``coarse`` (or
        ``(coarse, conf)``) as :func:`ssm_coarse_chunk`.
        """
        ssm = self.ssm
        s, f_hi = self.s, self.s + n_read
        assert self.state[0] is not None, "read() before any advance(): the store is empty"
        assert self.f == 1 or self.h_addr is not None, f"a {self.f}x-folded address grid needs hoist() first"

        B = c2w.shape[0]
        K_lat = K[:, s:f_hi].float()
        if self.h_addr is not None:
            addr, c2w_lat, tpf = self.h_addr[:, s:f_hi], self.h_c2w_lat[:, s:f_hi], self.tpf
            K_lat = self.h_K_lat[:, s:f_hi]  # latent-rate; K itself is pixel-rate under a fold
        else:  # the queried frames' content is never written; zeros match the pad of ssm_coarse_chunk
            zeros = c2w.new_zeros(B, n_read, ssm.latent_ch, *self._grid())
            addr, _content, tpf, c2w_lat = _read_addresses_and_content(
                ssm, zeros.to(self._dtype()), c2w[:, s:f_hi].float(), K[:, s:f_hi].float()
            )
        addr_q = rearrange(addr, "b t p h d -> b (t p) h d")

        rep_read_tok = None
        if ssm.gta_value_warp or ssm.gta_qk_warp:
            _, rep_r_frame = se3_value_reps(c2w_lat)
            rep_read_tok = to_token_reps(rep_r_frame, tpf)
        q_time = None
        if ssm.temporal_rope:
            q_time = torch.arange(s, f_hi, device=c2w.device).repeat_interleave(tpf)[None].expand(B, -1)

        hidden = ssm._seed(addr_q, rep_read_tok)
        for li, blk in enumerate(ssm.blocks):
            hidden = blk.read_from_state(
                hidden, addr_q, q_time, self.state[li], use_chunk=self.use_chunk,
                rep_read_tok=rep_read_tok, tpf=tpf,
            )  # fmt: skip

        coarse, conf = ssm._readout(
            hidden, n_read, ssm._detok_pose(addr_q, n_read), ssm._detok_rays(c2w_lat, K_lat)
        )
        return (coarse, conf) if return_conf else coarse

    def _grid(self) -> tuple[int, int]:
        return int(self.ssm.latent_h), int(self.ssm.latent_w)

    def _dtype(self):
        return next(self.ssm.parameters()).dtype
