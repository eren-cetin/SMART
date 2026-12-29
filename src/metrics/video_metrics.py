"""Per-frame image-quality metrics over decoded videos.

Routes each frame through src.metrics.image_metrics (`compute_psnr` / `compute_ssim` /
`compute_lpips`), optionally restricted to region masks.
"""

from __future__ import annotations

import numpy as np
import torch

from .image_metrics import compute_lpips, compute_psnr, compute_ssim


def _to_bchw01(vid) -> torch.Tensor:
    """Coerce a video to ``(T, 3, H, W)`` float in ``[0, 1]``.

    Accepts ``(T, 3, H, W)`` or ``(T, H, W, 3)``, uint8 ``[0, 255]`` or float ``[0, 1]``,
    as a numpy array or a torch tensor.
    """
    x = vid if isinstance(vid, torch.Tensor) else torch.as_tensor(np.asarray(vid))
    if x.ndim != 4:
        raise ValueError(f"expected a 4D video, got shape {tuple(x.shape)}")

    if x.shape[1] != 3 and x.shape[-1] == 3:  # (T, H, W, 3) -> (T, 3, H, W)
        x = x.permute(0, 3, 1, 2)

    x = x.float()
    if float(x.max()) > 1.5:  # uint8 [0, 255] -> [0, 1]
        x = x / 255.0

    return x.contiguous()


def per_frame_video_metrics(
    pred,
    target,
    device: str = "cuda",
    lpips_net: str = "alex",
    with_lpips: bool = True,
    masks: dict[str, torch.Tensor] | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-frame image PSNR / SSIM / LPIPS between two aligned decoded videos.

    Args:
        pred: Candidate video, ``(T, 3, H, W)`` or ``(T, H, W, 3)``, uint8 or float.
        target: Reference video, same shape and length as ``pred``.
        device: Device to run the metrics on.
        lpips_net: Backbone for LPIPS (``"alex"`` or ``"vgg"``).
        with_lpips: If False, or if the ``lpips`` package is unavailable, LPIPS is left as NaN.
        masks: Optional `{region: (T, 1, H, W) bool}` from masks.region_masks, adding a restricted
            MSE / SSIM per region (LPIPS pools over the whole frame, so it is not masked).

    Returns:
        Dict of `(T,)` float64 arrays: psnr (dB), ssim, lpips (NaN when unavailable) and mse (0-1
        scale, for pooled PSNR). With masks, also mse@<region> and ssim@<region> (NaN where the
        region is empty), n@<region> (kept element count, the pooling weight) and n@frame.

    Raises:
        ValueError: If the two videos, or a mask and the video, disagree in shape or length.
    """
    p = _to_bchw01(pred).to(device)
    t = _to_bchw01(target).to(device)
    if p.shape != t.shape:
        raise ValueError(f"pred/target shape mismatch: {tuple(p.shape)} vs {tuple(t.shape)}")

    n = p.shape[0]
    out = {"psnr": np.empty(n), "ssim": np.empty(n), "lpips": np.full(n, np.nan), "mse": np.empty(n)}
    do_lpips = with_lpips

    masks = masks or {}
    for name, m in masks.items():
        if m.shape[0] != n:
            raise ValueError(f"mask {name!r} has {m.shape[0]} frames, video has {n}")

        out[f"mse@{name}"] = np.full(n, np.nan)
        out[f"ssim@{name}"] = np.full(n, np.nan)
        out[f"n@{name}"] = np.zeros(n)

    if masks:  # whole-frame element count, the denominator the region counts are a fraction of
        out["n@frame"] = np.full(n, float(p[0].numel()))

    for i in range(n):
        a, b = p[i : i + 1], t[i : i + 1]
        se = (a - b).pow(2)
        out["psnr"][i] = compute_psnr(a, b).item()
        out["ssim"][i] = compute_ssim(a, b).item()
        out["mse"][i] = se.mean().item()

        if masks:
            ssim_map = compute_ssim(a, b, return_map=True)

        for name, m in masks.items():
            # Broadcast (1, 1, H, W) over the 3 colour channels, so the count is in elements (not
            # pixels) and matches the unmasked mean's denominator exactly.
            k = m[i : i + 1].to(device).expand_as(se)
            cnt = int(k.sum().item())
            out[f"n@{name}"][i] = cnt
            if cnt:
                out[f"mse@{name}"][i] = se[k].mean().item()
                out[f"ssim@{name}"][i] = ssim_map[k].mean().item()

        if do_lpips:
            try:
                out["lpips"][i] = compute_lpips(a, b, net=lpips_net).item()
            except ImportError:
                do_lpips = False  # lpips package missing: leave the rest NaN

    return out
