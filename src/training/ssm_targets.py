"""Query-target sampling for the memory trainer: which frame each position reads back.

Used by ``train_memory`` for training and for its fixed-seed evals. The functions draw from the global
torch RNG in a fixed order, so a given seed reproduces the same targets.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.model.camera.covisibility import frustum_cover as _frustum_cover


def sample_targets(
    B: int,
    T: int,
    device,
    p_future: float = 0.5,
    p_current: float = 0.1,
    p_fusion: float = 0.0,
    p_control: float = 0.0,
    c2w_norm: Tensor | None = None,
    K: Tensor | None = None,
    pos_eps: float = 0.06,
    head_cos: float = 0.9,
    cov_k: int = 2,
    probe_depths: tuple[float, ...] = (0.5, 1.0, 2.0),
    cov_depth_max: float = 3.0,
    head_cos_fus: float = -1.0,
    min_gap: int = 0,
    probe_level_pitch: float = 0.0,
    p_heldout: float = 0.0,
    heldout: Tensor | None = None,
    fusion_max_horizon: int = 0,
):
    """Draw the query target of every (batch, position) from a six-way partition.

    With cameras, each position ``t`` draws one regime (a regime with no available target falls through
    to the last):

      * ``p_future``: a future frame ``t' > t`` whose pose matches (position within ``pos_eps``, heading
        cosine above ``head_cos``) a frame already seen at ``s <= t``, so recallable from that visit.
      * ``p_current``: the current frame ``t`` (its own write is in the causal state).
      * ``p_fusion``: a future frame that is not a near-duplicate of any seen frame but is co-observed
        by at least ``cov_k`` seen frames, within ``fusion_max_horizon`` frames ahead when set.
      * ``p_control``: a future frame, not a near-duplicate, with zero covering seen frames; measured only.
      * ``p_heldout``: a reserved, never-written frame the walk has passed (``heldout`` mask, ``j < t``).
        Reserved frames are dropped from every other regime, and ``p_current`` is off there.
      * remainder: a random past writable frame ``j < t``.

    The geometry is pose-only, so this samples at the frame rate of ``c2w_norm``;
    :func:`subsample_targets` folds pixel-rate targets onto the latent grid afterwards. With
    ``c2w_norm=None`` it falls back to next-frame / random-past targets.

    Args:
        B: Batch size.
        T: Frames per clip.
        device: Device of the draw.
        p_future: Probability of the revisit regime.
        p_current: Probability of the current-frame regime.
        p_fusion: Probability of the novel-view regime.
        p_control: Probability of the unfusable control regime.
        c2w_norm: ``(B, T, 4, 4)`` frame-0-rebased cameras, or None.
        K: ``(B, T, 3, 3)`` intrinsics; required with cameras.
        pos_eps: Position gate of a pose match (world units).
        head_cos: Heading-cosine gate of a pose match.
        cov_k: Minimum number of covering seen frames of a fusion target.
        probe_depths: Depths of the frustum probe points.
        cov_depth_max: Maximum depth at which an observer covers a probe point.
        head_cos_fus: Heading-cosine gate between a fusion target and its observers; -1 disables.
        min_gap: Minimum age (frames) of a revisit match or frustum observer, so consecutive frames on
            slow data do not count as revisits. The novelty test stays ungated.
        probe_level_pitch: Pitch (degrees) the frustum probes are levelled to.
        p_heldout: Probability of the held-out regime.
        heldout: ``(B, T)`` bool mask of reserved frames, or None.
        fusion_max_horizon: Maximum frames ahead of a fusion or control target; 0 disables.

    Returns:
        ``(target (B, T) long, info)``: ``info`` holds the regime masks (``is_future``, ``is_current``,
        ``is_fusion``, ``is_control``, ``is_heldout``, each ``(B, T)`` bool) and the availability
        fractions (``revisit_frac``, ``fusion_frac``, ``control_frac``).
    """
    t_idx = torch.arange(T, device=device)
    cur = t_idx[None].expand(B, T)  # target = t (read the current frame's own write back)
    nxt = (t_idx + 1).clamp(max=T - 1)[None].expand(B, T)
    past = (torch.rand(B, T, device=device) * t_idx.float()[None]).floor().long()  # in [0, t-1]; 0 at t=0
    has_past = (t_idx >= 1)[None].expand(B, T)
    zeros = torch.zeros(B, T, dtype=torch.bool, device=device)

    if c2w_norm is None:
        assert heldout is None, "the held-out regime needs cameras"
        has_next = (t_idx < T - 1)[None].expand(B, T)
        use_next = ((torch.rand(B, T, device=device) < p_future) & has_next) | ~has_past
        info = {
            "is_future": use_next,
            "is_current": zeros,
            "is_fusion": zeros,
            "is_control": zeros,
            "is_heldout": zeros,
            "revisit_frac": 0.0,
            "fusion_frac": 0.0,
            "control_frac": 0.0,
        }
        return torch.where(use_next, nxt, past), info

    # Pose of every frame (rebased c2w): translation + +z heading.
    pos = c2w_norm[:, :, :3, 3].float()  # (B, T, 3)
    fwd = c2w_norm[:, :, :3, 2].float()
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # (B, T, 3)
    posd = torch.cdist(pos, pos)  # (B, T, T): [t', s]
    cos = torch.einsum("bid,bjd->bij", fwd, fwd).clamp(-1.0, 1.0)
    eye = torch.eye(T, device=device, dtype=torch.bool)
    match = (posd < pos_eps) & (cos > head_cos) & ~eye  # (B, t', s): frame t' pose-matches frame s
    # Reserved (held-out) frames are never in memory: neither revisit evidence nor frustum observers.
    obs_ok = None if heldout is None else ~heldout[:, None, :]  # (B, 1, s)
    if obs_ok is not None:
        match = match & obs_ok

    # seen[b, t, t'] = exists s <= t with match[b, t', s] -> cumulative OR over the s axis up to t.
    seen = torch.cummax(match.int(), dim=2).values.bool().transpose(1, 2)  # (B, t, t')
    gap_ok = (t_idx[:, None] - t_idx[None, :]).abs() >= min_gap if min_gap > 0 else None  # (t', s)
    if gap_ok is None:
        seen_rev = seen
    else:
        seen_rev = torch.cummax((match & gap_ok[None]).int(), dim=2).values.bool().transpose(1, 2)

    future = (t_idx[None, :] > t_idx[:, None])[None]  # (1, t, t'): t' > t

    # Frustum coverage: ncov[b, t, t'] = # seen frames (s <= t) that co-observed t' from nearby.
    cover = _frustum_cover(
        c2w_norm.float(), K.float(), probe_depths, cov_depth_max, level_pitch_deg=probe_level_pitch
    )  # (B, t', s)
    # Same-face co-visibility: drop observers looking perpendicular to or away from the target, so a
    # covering frame saw its content. cos is (B, t', s) = heading(t') . heading(s); -1.0 disables.
    cover = cover & (cos > head_cos_fus)

    if obs_ok is not None:
        cover = cover & obs_ok

    if gap_ok is not None:
        cover = cover & gap_ok[None]

    ncov = torch.cumsum(cover.int(), dim=2).transpose(1, 2)  # (B, t, t')

    revisit_valid = seen_rev & future  # future near-duplicate of a temporally-distant seen pose
    fusion_valid = future & ~seen & (ncov >= cov_k)  # novel pose, multi-view co-observed
    control_valid = future & ~seen & (ncov == 0)  # novel pose, never co-observed (unfusable)

    # Cap how far ahead a novel-pose target may sit. Frustum coverage tests geometry, not resolution:
    # a place 100 frames of walking away was only ever seen as a few pixels, so it passes the gate
    # while being unrenderable in detail.
    if fusion_max_horizon > 0:
        near = (t_idx[None, :] - t_idx[:, None]) <= fusion_max_horizon  # (t, t')
        fusion_valid = fusion_valid & near[None]
        control_valid = control_valid & near[None]

    if heldout is not None:  # reserved frames are targets of the held-out regime only
        tgt_ok = ~heldout[:, None, :]  # (B, 1, t')
        revisit_valid = revisit_valid & tgt_ok
        fusion_valid = fusion_valid & tgt_ok
        control_valid = control_valid & tgt_ok

    def _pick(valid):  # random valid t' per (b, t): argmax of uniform noise over the valid set
        noise = torch.where(valid, torch.rand(B, T, T, device=device), torch.full_like(posd, -1.0))
        return noise.argmax(dim=2), valid.any(dim=2)  # (B, T), (B, T)

    t_rev, has_rev = _pick(revisit_valid)
    t_fus, has_fus = _pick(fusion_valid)
    t_ctl, has_ctl = _pick(control_valid)

    if heldout is not None:
        # Past-recall falls back to writable frames (frame 0 is never reserved, so every t >= 1 keeps
        # one). The held-out pick is a reserved frame the walk has passed (j < t): context exists on
        # both sides, so the target is feasible; ahead-of-t reserved frames are never drawn.
        past_any = (t_idx[None, :] < t_idx[:, None])[None]  # (1, t, t')
        past, _ = _pick(past_any & ~heldout[:, None, :])
        t_ho, has_ho = _pick(past_any & heldout[:, None, :])
    else:
        t_ho, has_ho = past, zeros

    # Six-way partition over disjoint u-bands; a band with no available target falls through to past.
    u = torch.rand(B, T, device=device)
    b0, b1, b2, b3 = (
        p_future,
        p_future + p_current,
        p_future + p_current + p_fusion,
        (p_future + p_current + p_fusion + p_control),
    )
    b4 = b3 + p_heldout
    is_future = (u < b0) & has_rev
    is_current = (u >= b0) & (u < b1)
    if heldout is not None:
        is_current = is_current & ~heldout  # no own write to read back at a reserved position

    is_fusion = (u >= b1) & (u < b2) & has_fus
    is_control = (u >= b2) & (u < b3) & has_ctl
    is_heldout = (u >= b3) & (u < b4) & has_ho

    target = past  # default = past-recall (also catches band positions with no available target)
    target = torch.where(is_current, cur, target)
    target = torch.where(is_future, t_rev, target)
    target = torch.where(is_fusion, t_fus, target)
    target = torch.where(is_control, t_ctl, target)
    target = torch.where(is_heldout, t_ho, target)
    info = {
        "is_future": is_future,
        "is_current": is_current,
        "is_fusion": is_fusion,
        "is_control": is_control,
        "is_heldout": is_heldout,
        "revisit_frac": float(has_rev.float().mean()),
        "fusion_frac": float(has_fus.float().mean()),
        "control_frac": float(has_ctl.float().mean()),
    }
    return target, info


@torch.no_grad()
def draw_heldout(B: int, LT: int, frac: float, block: int, device, gap: int = 1) -> Tensor | None:
    """Reserve ``round(frac * (LT-1) / block)`` runs of ``block`` latent frames per clip as held-out targets.

    Uniform over the placements where the first and last frame are never reserved (frame 0 seeds the
    memory; the last frame has no later position to be queried from) and consecutive runs are at least
    ``gap`` written frames apart, so every run has written context on both sides. The run count depends
    only on ``(LT, frac, block)``, so the writes per clip are constant.

    Returns:
        The ``(B, LT)`` bool mask of reserved frames, or None (consuming no RNG) when ``frac <= 0``.
    """
    if frac <= 0.0 or LT < 3:
        return None
    b, g = max(1, int(block)), max(1, int(gap))
    k = max(1, int(round(frac * (LT - 1) / b)))
    # Sorted picks c_0 < ... < c_{k-1} from range(M) map to starts 1 + c_i + i*(b+g-1): strictly
    # increasing picks supply one gap frame, the shift the other b+g-2, and M keeps the last run's
    # end at most at LT-2.
    while k > 0 and (M := LT - 1 - b - (k - 1) * (b + g - 1)) < k:
        k -= 1
    if k == 0:
        return None
    c = torch.rand(B, M, device=device).topk(k, dim=1).indices.sort(dim=1).values  # (B, k)
    starts = 1 + c + (b + g - 1) * torch.arange(k, device=device)[None]
    t = torch.arange(LT, device=device)[None, None]  # (1, 1, LT)
    out = ((t >= starts[..., None]) & (t < starts[..., None] + b)).any(dim=1)  # (B, LT)
    assert not out[:, 0].any() and not out[:, -1].any(), "first/last frame reserved"
    return out


REGIME_MASKS = ("is_future", "is_current", "is_fusion", "is_control", "is_heldout")


def assign_heldout_queries(target: Tensor, info: dict, heldout: Tensor | None, k: int) -> tuple[Tensor, dict]:
    """Guarantee every reserved frame is queried: overwrite ``k`` later positions per reserved frame.

    The i.i.d. ``p_heldout`` band almost never draws late reserved frames (few positions follow them).
    Here each reserved frame ``j`` takes ``k`` distinct unassigned positions ``t > j`` at random, latest
    ``j`` first so the scarce tail positions go to the frames that need them. Assigned positions become
    ``is_heldout`` queries of ``j`` and drop the regime the band draw gave them. Band draws whose fold
    landed on the query's own latent frame are first moved to an earlier reserved frame. No-op without a
    reserved set; ``k <= 0`` keeps only that clean-up.
    """
    if heldout is None:
        return target, info
    B, T = target.shape
    dev = target.device
    target = target.clone()
    masks = {n: info[n].clone() for n in REGIME_MASKS}
    t_all = torch.arange(T, device=dev)
    for b in range(B):
        # A band draw folded onto the query's own latent frame (target == t) is a reserved frame the
        # walk has not passed yet: move it to an earlier reserved frame, else to past-recall.
        for t in (masks["is_heldout"][b] & (target[b] >= t_all)).nonzero().flatten().tolist():
            prev = heldout[b, :t].nonzero().flatten()
            if prev.numel():
                target[b, t] = prev[torch.randint(prev.numel(), (1,), device=dev)]
            else:
                wr = (~heldout[b, :t]).nonzero().flatten()  # frame 0 is never reserved
                target[b, t] = wr[torch.randint(wr.numel(), (1,), device=dev)]
                masks["is_heldout"][b, t] = False
        if k <= 0:
            continue
        taken = torch.zeros(T, dtype=torch.bool, device=dev)
        for j in heldout[b].nonzero().flatten().flip(0).tolist():
            cand = torch.arange(j + 1, T, device=target.device)
            cand = cand[~taken[cand]]
            if cand.numel() == 0:
                continue
            pick = cand[torch.randperm(cand.numel(), device=target.device)[:k]]
            taken[pick] = True
            target[b, pick] = j
            for n, m in masks.items():
                m[b, pick] = n == "is_heldout"
    return target, {**info, **masks}


def heldout_to_pixel(heldout_lat: Tensor, PT: int, f: int = 4) -> Tensor:
    """Map ``(B, LT)`` reserved latent frames to a ``(B, PT)`` pixel-rate mask by the Wan owner map.

    Pixel frame ``p`` is reserved iff its owner latent ``(p + f - 1) // f`` is (frame 0 never), the
    same rule :func:`subsample_targets` folds targets with, so the kept ``p*`` slot and the latent
    label always agree.
    """
    owner = ((torch.arange(PT, device=heldout_lat.device) + f - 1) // f).clamp_(max=heldout_lat.shape[1] - 1)
    return heldout_lat[:, owner]


def subsample_targets(target: Tensor, info: dict, subsample_factor: int) -> tuple[Tensor, dict]:
    """Fold pixel-rate query targets onto the Wan-VAE latent grid.

    The VAE compresses time by ``f``: latent frame 0 owns pixel frame 0 and latent frame ``i >= 1`` owns
    pixel frames ``[f*i - (f-1), f*i]``, i.e. ``owner(t) = (t + f - 1) // f``. Each latent frame keeps one
    of its ``f`` pixel targets: the pixel frame ``p*`` whose owner is least common in the group, the latest
    on ties (so the group's last frame when all owners differ). The regime masks follow the same ``p*``,
    so target and masks label the same query (``is_control`` gates the backprop).

    Args:
        target: ``(B, PT)`` long per-pixel-frame targets, values in ``[0, PT)``.
        info: The regime masks of :func:`sample_targets`; scalars pass through.
        subsample_factor: The VAE's temporal downsample ``f``.

    Returns:
        ``(target_lat (B, LT) long, info_lat)`` on the latent grid.
    """
    B, PT = target.shape
    f = int(subsample_factor)
    LT = 1 + (PT - 1) // f
    G = LT - 1  # number of full f-frame groups (latent frames 1..LT-1); frame 0 is its own group
    n_full = G * f  # pixel frames [1 : 1+n_full] tile the G groups exactly

    # Owner latent index of every pixel-frame target (causal Wan mapping), clamped in-range.
    owner = ((target + (f - 1)) // f).clamp_(0, LT - 1)  # (B, PT) long

    # Groups 1..LT-1: keep the min-within-group-count owner, latest pixel position on ties.
    og = owner[:, 1 : 1 + n_full].reshape(B, G, f)  # (B, G, f) owner per group slot
    # Within-group count of each slot's owner value (f is tiny, so pairwise equality is cheap).
    freq = (og[..., :, None] == og[..., None, :]).sum(-1)  # (B, G, f)
    is_min = freq == freq.amin(dim=-1, keepdim=True)  # (B, G, f) min-count slots
    pos = torch.arange(f, device=target.device)  # (f,)
    j_star = torch.where(is_min, pos, pos.new_full((), -1)).amax(-1, keepdim=True)  # (B, G, 1)

    def _pick(x: Tensor) -> Tensor:  # (B, PT) -> (B, LT): frame 0 + p*-gathered group value
        grp = x[:, 1 : 1 + n_full].reshape(B, G, f).gather(-1, j_star).squeeze(-1)  # (B, G)
        return torch.cat([x[:, :1], grp], dim=1)

    target_lat = _pick(owner)
    info_lat = {k: (_pick(v) if torch.is_tensor(v) else v) for k, v in info.items()}
    return target_lat, info_lat


@torch.no_grad()
@torch.no_grad()
def heldout_eval_targets(B: int, LT: int, cfg, device, scene_idx: int = 0) -> tuple[Tensor, Tensor] | None:
    """Return the fixed-seed held-out eval targets, or None when ``evaluate.heldout_frac`` is unset.

    Reserved frames come from :func:`draw_heldout` (``evaluate.heldout_frac`` / ``heldout_block``) and
    each is queried from ``evaluate.heldout_queries`` later positions (:func:`assign_heldout_queries`),
    which ``valid`` marks. Seeded from ``evaluate.heldout_seed + scene_idx`` with the global RNG restored,
    so every model and checkpoint sees the same reserved set per scene.

    Returns:
        ``(reserved (B, LT) bool, target (B, LT) long, valid (B, LT) bool)``.
    """
    frac = float(cfg.evaluate.get("heldout_frac", 0.0) or 0.0)
    if frac <= 0.0:
        return None
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    try:
        torch.manual_seed(int(cfg.evaluate.get("heldout_seed", 0) or 0) + int(scene_idx))
        hm = draw_heldout(
            B,
            LT,
            frac,
            int(cfg.evaluate.get("heldout_block", 1) or 1),
            device,
            gap=int(cfg.evaluate.get("heldout_gap", 1) or 1),
        )
        zeros = torch.zeros(B, LT, dtype=torch.bool, device=device)
        tgt, info = assign_heldout_queries(
            torch.arange(LT, device=device)[None].expand(B, LT),
            dict.fromkeys(REGIME_MASKS, zeros),
            hm,
            int(cfg.evaluate.get("heldout_queries", 2) or 2),
        )
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)
    return hm, tgt, info["is_heldout"]


def fusion_eval_targets(
    B: int, pt: int, c2w_norm: Tensor, K: Tensor, cfg, device, pixel_space: bool, no_fold: bool = False
) -> tuple[Tensor, Tensor] | None:
    """Return fixed-seed fusion-regime query targets for eval: ``(target, is_fusion)`` or ``None``.

    :func:`sample_targets` with ``p_fusion=1`` and the run's own fusion gates, so eval scores the regime
    training optimizes. Seeded from ``evaluate.fusion_seed`` with the global RNG restored. Positions with
    no fusion target fall through to past recall and are excluded by the returned mask.

    Args:
        B: Batch size.
        pt: Pixel-rate frame count, the rate the gates are computed at.
        c2w_norm: ``(B, pt, 4, 4)`` frame-0-rebased cameras.
        K: ``(B, pt, 3, 3)`` intrinsics.
        cfg: Run config; ``None`` is returned when it has no ``train`` block.
        device: Device the targets are built on.
        pixel_space: False folds the pixel-rate draw onto the Wan latent grid.
        no_fold: Skip that fold (stride-1 latents).
    """
    tcfg = cfg.get("train", None)
    if tcfg is None:
        return None

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    try:
        torch.manual_seed(int(cfg.evaluate.get("fusion_seed", 0)))
        target, info = sample_targets(
            B,
            pt,
            device,
            p_future=0.0,
            p_current=0.0,
            p_fusion=1.0,
            p_control=0.0,
            c2w_norm=c2w_norm,
            K=K,
            pos_eps=float(tcfg.get("revisit_pos_eps", 0.06)),
            head_cos=float(tcfg.get("revisit_head_cos", 0.9)),
            cov_k=int(tcfg.get("fusion_cov_k", 2)),
            probe_depths=tuple(tcfg.get("fusion_probe_depths", [0.5, 1.0, 2.0])),
            cov_depth_max=float(tcfg.get("fusion_cov_depth_max", 3.0)),
            head_cos_fus=float(tcfg.get("fusion_head_cos", -1.0)),
            min_gap=int(tcfg.get("revisit_min_gap", 0)),
            fusion_max_horizon=int(tcfg.get("fusion_max_horizon", 0)),
        )
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)

    if not pixel_space and not no_fold:  # Wan 4x fold only; stride-1 latents already sit on the latent grid
        target, info = subsample_targets(target, info, subsample_factor=4)

    return target, info["is_fusion"]
