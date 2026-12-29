"""Evaluation videos: the decoded GT / prediction / difference views, masks and per-frame chunk tags."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from src.data.frames import pix_to_lat


def conf_to_video(conf: torch.Tensor, size: int = 256) -> np.ndarray:
    """Render a ``(T, H, W)`` confidence map as a grayscale uint8 video (log-scale, clip-normalized)."""
    c = conf.float().log()
    c = (c - c.min()) / (c.max() - c.min()).clamp_min(1e-8)
    v = F.interpolate(c[:, None], size=(size, size), mode="nearest")
    return (v.expand(-1, 3, -1, -1) * 255.0).round().byte().cpu().numpy()


def seen_mask_to_video(codes: torch.Tensor, size: int = 256) -> np.ndarray:
    """Render ``(T, H, W)`` visibility codes as a colour-coded ``(T, 3, size, size)`` uint8 video.

    Green = surface the forward leg saw, red = surface it never saw, grey = sky/border. Played
    next to the ground-truth return leg, it makes a temporal misalignment of the mask visible.
    """
    from src.metrics.masks import NO_GEOMETRY, SEEN, UNSEEN

    c = torch.as_tensor(codes)
    palette = {SEEN: (40, 180, 90), UNSEEN: (200, 60, 60), NO_GEOMETRY: (110, 110, 110)}
    rgb = torch.zeros(c.shape[0], 3, *c.shape[1:], dtype=torch.uint8)
    for code, colour in palette.items():
        hit = c == code
        for ch, val in enumerate(colour):
            rgb[:, ch][hit] = val

    v = F.interpolate(rgb.float(), size=(size, size), mode="nearest")
    return v.byte().cpu().numpy()


def mask_overlay_video(video: np.ndarray, keep: torch.Tensor, dim: float = 0.18) -> np.ndarray:
    """Darken everything outside ``keep`` in a ``(T, 3, H, W)`` uint8 video.

    Args:
        video: Frames to dim, channels-first uint8.
        keep: ``(T, 1, H, W)`` (or ``(T, H, W)``) boolean mask of the region to leave at full
            brightness, i.e. the pixels the masked metric scores.
        dim: Brightness multiplier applied outside the region.

    Returns:
        The dimmed video, same shape and dtype.
    """
    k = torch.as_tensor(keep)
    if k.ndim == 3:
        k = k[:, None]

    v = torch.as_tensor(np.asarray(video)).float()
    return v.mul(torch.where(k, 1.0, dim)).round().clamp(0, 255).byte().cpu().numpy()


def overlay_frame_tags(
    video: np.ndarray, lat_idx: np.ndarray, fpc: int, chunk_n: int | None = None
) -> np.ndarray:
    """Draw a per-frame ``f{t_lat} <segment>`` tag in the top-left of a ``(T_pix, 3, H, W)`` uint8 video.

    With ``chunk_n`` (DiT): frame 0 is ``cond``, frame ``t >= 1`` is chunk ``(t - 1) // chunk_n``.
    Without it (memory trainer): frame 0 is ``seed``, frames below ``fpc`` are ``img-cond``, the rest
    chunk ``t // fpc - 1``.

    Args:
        video: ``(T_pix, 3, H, W)`` uint8 video.
        lat_idx: ``(T_pix,)`` latent frame index of each pixel frame.
        fpc: Frames per chunk of the memory-trainer convention.
        chunk_n: Generation chunk size; selects the DiT convention.

    Returns:
        The tagged video, same shape and dtype.
    """
    H = video.shape[2]
    font_size = max(9, H // 28)
    shadow = max(1, font_size // 9)
    pad = max(2, font_size // 3)

    try:
        from matplotlib import font_manager

        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), font_size)
    except Exception:
        font = ImageFont.load_default()

    chw_last = video.transpose(0, 2, 3, 1).copy()  # (T_pix, H, W, 3)

    for t_pix in range(chw_last.shape[0]):
        t_lat = int(lat_idx[t_pix])
        if chunk_n is not None:
            label = "f0 cond" if t_lat == 0 else f"f{t_lat} chunk {(t_lat - 1) // chunk_n}"
        elif t_lat == 0:
            label = "f0 seed"
        elif t_lat < fpc:
            label = f"f{t_lat} img-cond"
        else:
            label = f"f{t_lat} chunk {(t_lat // fpc) - 1}"

        img = Image.fromarray(chw_last[t_pix])
        draw = ImageDraw.Draw(img)
        draw.text((pad + shadow, pad + shadow), label, fill=(0, 0, 0), font=font)
        draw.text((pad, pad), label, fill=(255, 230, 80), font=font)
        chw_last[t_pix] = np.array(img)

    return chw_last.transpose(0, 3, 1, 2)


def decode_latents_to_video(latents: torch.Tensor, vae_dec) -> torch.Tensor:
    """Decode ``(1, T, C, H, W)`` latents to a ``(T_pix, 3, H, W)`` fp32 CPU video in ``[0, 1]``.

    ``vae_dec=None`` is the pixel-space passthrough: the input is already a 0-1 RGB clip and is
    returned clamped.
    """
    if vae_dec is None:  # pixel space: frames are already 0-1 RGB, no decode
        return latents[0].float().clamp(0, 1).cpu()

    pix, _ = vae_dec(latents.float().half(), *([None] * 55))
    return pix[0].cpu().float().add_(1).mul_(0.5).clamp_(0, 1)


def gt_pred_diff_videos(
    latents: torch.Tensor,
    pred_latents: torch.Tensor,
    vae_dec,
    fpc: int,
    size: int | None = None,
    tag: bool = True,
    chunk_n: int | None = None,
    pixel_space: bool = False,
    diff: bool = True,
    gt: bool = True,
    gt_pixels: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Build the decoded prediction, GT and difference views as separate videos.

    Args:
        latents: ``(1, T, C, H, W)`` GT frames (latents, or 0-1 RGB when ``pixel_space``).
        pred_latents: ``(1, T - 1, C, H, W)`` predictions of frames ``1..T-1``; the GT frame 0 is
            prepended so both views share the timeline.
        vae_dec: Wan-VAE decoder (unused when ``pixel_space``).
        fpc: Frames per chunk of the memory-trainer tag (unused when ``chunk_n`` is set).
        size: Upscale every frame to ``(size, size)`` before tagging.
        tag: Overlay the per-frame tag of :func:`overlay_frame_tags`.
        chunk_n: Generation chunk size; selects the DiT tag convention.
        pixel_space: The inputs are already 0-1 RGB frames; no decode, 1:1 in time.
        diff: Also build ``diff5x`` (``5 * |gt - pred|``, clamped); needs ``gt``.
        gt: Also build the GT view.
        gt_pixels: ``(1, T_raw, 3, H, W)`` raw frames in ``[0, 1]``; when given they are the GT view
            instead of the VAE round trip.

    Returns:
        ``{"pred", "gt", "diff5x"}`` (the last two only when asked for), each a ``(T_pix, 3, H, W)``
        uint8 video.
    """
    if diff and not gt:
        raise ValueError("diff=True requires gt=True (the diff view is |gt - pred|)")

    pred_full = torch.cat([latents[:, :1], pred_latents.to(latents.dtype)], dim=1)
    if pixel_space:
        # Frames are already 0-1 RGB (B=1, T, 3, H, W): no decode and no temporal expansion.
        pred01 = pred_full[0].float().clamp(0, 1).cpu()
    else:
        pred01 = decode_latents_to_video(pred_full, vae_dec)

    gt01 = None
    if gt:
        if gt_pixels is not None:
            # decode(encode(x)) is not ground truth: comparing against it hides the VAE's own
            # reconstruction error. The encoder consumes only 1 + 4*(T_lat - 1) frames and drops
            # the rest, so trim the raw clip to the decoded timeline.
            gt01 = gt_pixels[0].float().clamp(0, 1).cpu()[: pred01.shape[0]]
        elif pixel_space:
            gt01 = latents[0].float().clamp(0, 1).cpu()
        else:
            gt01 = decode_latents_to_video(latents, vae_dec)

    diff01 = (gt01 - pred01).abs().mul(5).clamp(0, 1) if diff else None

    if size is not None:
        # Upscale the [0, 1] cells before tagging so the labels stay crisp.
        def _rs(v: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.interpolate(v, size=(size, size), mode="bilinear", align_corners=False)

        pred01 = _rs(pred01)

        if gt:
            gt01 = _rs(gt01)

        if diff:
            diff01 = _rs(diff01)

    # GT and prediction share the frame count (the prediction prepends GT frame 0), so the prediction
    # gives the timeline. Pixel space is 1:1 in time; the Wan VAE expands T_lat latents to T_pix frames.
    lat_idx = np.arange(pred01.shape[0]) if pixel_space else pix_to_lat(pred01.shape[0], latents.shape[1])

    def to_video(v01: torch.Tensor) -> np.ndarray:
        arr = v01.mul(255).clamp(0, 255).to(torch.uint8).numpy()  # (T_pix, 3, H, W)
        return overlay_frame_tags(arr, lat_idx, fpc, chunk_n) if tag else arr

    out = {"pred": to_video(pred01)}

    if gt:
        out["gt"] = to_video(gt01)

    if diff:
        out["diff5x"] = to_video(diff01)

    return out
