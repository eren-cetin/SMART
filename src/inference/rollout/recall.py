"""Reverse-leg recall for a bare memory model: prefill with the forward leg, read the rest write-free."""

from __future__ import annotations

import torch

from src.data.camera_geometry import rebase_c2w
from src.data.frames import pix_to_lat
from src.model.vae.vae_utils import vae_encode
from src.tasks.reversal_common import decode_uint8
from src.visualization.eval_videos import conf_to_video


@torch.no_grad()
def recall_reverse(
    model,
    full: dict,
    legs,
    pixel_space: bool,
    vae_enc,
    vae_dec,
    dtype: torch.dtype,
    device: str,
    coarse_chunk,
    size: int = 256,
) -> dict:
    """Recall the turn+backward legs from a forward-prefilled memory.

    Encodes the whole ``[fwd|turn|bwd]`` clip once, writes only the forward-owned frames into the memory
    and reads the turn+backward poses write-free, so none of their content can leak. GT and prediction
    are decoded with the forward frames as causal context and sliced at the forward boundary, so nothing
    decodes from a bare mid-sequence latent.

    Args:
        model: The memory model.
        full: The episode's ``image`` / ``c2w`` / ``K`` (and optional ``seen_mask``) over all legs.
        legs: ``(n_fwd, n_turn, n_bwd)`` pixel-frame counts.
        pixel_space: The memory stores RGB frames, not latents.
        vae_enc: VAE encoder (latent memories).
        vae_dec: VAE decoder (latent memories).
        dtype: Compute dtype.
        device: Compute device.
        coarse_chunk: The memory's chunk reader.
        size: Side of the confidence heatmap video.

    Returns:
        A dict with the decoded uint8 videos ``fwd_gt`` / ``gen_gt`` / ``gen_pred``; the per-frame
        turn+backward latent MSE ``pf_mse``; the read's confidence heatmap video ``conf_vid`` and its
        per-frame mean ``pf_conf`` (None without a conf head); and ``gen_mask`` (the turn+backward
        ``seen_mask`` codes on the decoded timeline, or None).
    """
    img = full["image"].to(device, dtype)  # (n_total, 3, H, W) 0-1 RGB
    seen = full.get("seen_mask", None)  # (n_total, h, w) uint8 visibility codes, or None
    c2w = full["c2w"][None].to(device, torch.float32)  # (1, n_total, 4, 4)
    c2w = rebase_c2w(c2w).to(dtype)  # frame-0 rebase (idempotent)
    K = full["K"][None].to(device, dtype)
    n_fwd = int(legs[0])

    if pixel_space:
        n_total = img.shape[0]
        mem = img[:n_fwd][None].contiguous()  # forward RGB memory
        read_frames = torch.arange(n_fwd, n_total, device=device)
        gen_pred, conf = coarse_chunk(model, mem, c2w, K, read_frames, return_conf=True)
        gen_pred = gen_pred.to(dtype)  # (1, n_gen, 3, H, W)
        gen_gt = img[n_fwd:][None]
        pf_mse = (gen_pred[0].float() - gen_gt[0].float()).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()
        conf_vid = pf_conf = None

        if conf is not None:
            conf_vid = conf_to_video(conf[0], size)
            pf_conf = conf[0].float().mean(dim=(1, 2)).cpu().numpy()

        return {
            "fwd_gt": decode_uint8(img[:n_fwd][None], None),
            "gen_gt": decode_uint8(gen_gt, None),
            "gen_pred": decode_uint8(gen_pred, None),
            "pf_mse": pf_mse,
            "conf_vid": conf_vid,
            "pf_conf": pf_conf,
            # Pixel space is 1:1 in time, so the reverse mask is just the tail of the clip.
            "gen_mask": None if seen is None else seen[n_fwd:n_total],
        }

    # Latent memory: encode the whole clip once and split at the forward-owned latent boundary.
    full_lat = vae_encode(vae_enc, img[None]).to(dtype)  # (1, LT_full, 16, lH, lW)
    # Stride-1 encoders (MilliVid) emit one latent per pixel frame, so the causal fold is the identity.
    no_fold = int(full_lat.shape[1]) == int(img.shape[0])
    lt_fwd = n_fwd if no_fold else 1 + (n_fwd - 1) // 4  # latents whose causal owners are purely forward
    mem = full_lat[:, :lt_fwd].contiguous()
    read_frames = torch.arange(lt_fwd, full_lat.shape[1], device=device)
    gen_pred, conf = coarse_chunk(model, mem, c2w, K, read_frames, return_conf=True)
    gen_pred = gen_pred.to(dtype)  # (1, LT_gen, 16, lH, lW)
    pf_mse = (gen_pred[0].float() - full_lat[0, lt_fwd:].float()).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()

    # Decode with the forward latents as causal context and keep the pixels from n_fwd_pix on.
    n_fwd_pix = lt_fwd if no_fold else 4 * (lt_fwd - 1) + 1
    pred_vid = decode_uint8(torch.cat([mem, gen_pred], dim=1), vae_dec)
    # GT is the raw clip, not its round trip; the encoder drops a tail of (T_pix - 1) % 4 frames, so
    # trim to the decoded length.
    gt_vid = decode_uint8(img[: pred_vid.shape[0]][None], None)
    conf_vid = pf_conf = None

    if conf is not None:  # latent-rate conf -> the decoded turn+backward pixel timeline (causal owners)
        idx = pix_to_lat(gt_vid.shape[0], full_lat.shape[1])[n_fwd_pix:] - lt_fwd
        cexp = conf[0][torch.as_tensor(idx, device=conf.device)]  # (n_gen_pix, H, W)
        conf_vid = conf_to_video(cexp, size)
        pf_conf = cexp.float().mean(dim=(1, 2)).cpu().numpy()

    return {
        "fwd_gt": gt_vid[:n_fwd_pix],
        "gen_gt": gt_vid[n_fwd_pix:],
        "gen_pred": pred_vid[n_fwd_pix:],
        "pf_mse": pf_mse,
        "conf_vid": conf_vid,
        "pf_conf": pf_conf,
        # Truncate to the decoded timeline before slicing at the forward boundary, or the mask drifts
        # off the frames it labels.
        "gen_mask": None if seen is None else seen[: gt_vid.shape[0]][n_fwd_pix:],
    }
