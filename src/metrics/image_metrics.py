"""Image quality metrics: PSNR, SSIM, LPIPS."""

import torch
import torch.nn.functional as F
from torch import Tensor

# LPIPS model cache, one model per backbone.
_lpips_models: dict = {}


def compute_psnr(pred: Tensor, target: Tensor, max_val: float = 1.0) -> Tensor:
    """Compute the peak signal-to-noise ratio between predicted and target images.

    Args:
        pred: Predicted images, ``(B, ...)``, values in ``[0, max_val]``.
        target: Target images, same shape as ``pred``.
        max_val: Maximum possible value (1.0 for normalized images, 255 for uint8).

    Returns:
        The PSNR in dB, computed per batch element and averaged over the batch (scalar tensor).
    """
    mse = F.mse_loss(pred, target, reduction="none")
    # reshape, not view: the input may be non-contiguous.
    mse = mse.reshape(mse.shape[0], -1).mean(dim=-1)
    psnr = 10 * torch.log10(max_val**2 / (mse + 1e-10))
    return psnr.mean()


def compute_ssim(
    pred: Tensor,
    target: Tensor,
    window_size: int = 11,
    C1: float = 0.01**2,
    C2: float = 0.03**2,
    return_map: bool = False,
) -> Tensor:
    """Compute the structural similarity index between predicted and target images.

    Args:
        pred: Predicted images, ``(B, C, H, W)`` or ``(C, H, W)``, values in ``[0, 1]``.
        target: Target images, same shape as ``pred``.
        window_size: Size of the Gaussian window.
        C1: Stability constant of the luminance term.
        C2: Stability constant of the contrast term.
        return_map: Return the per-pixel ``(B, C, H, W)`` SSIM map instead of its mean, so a caller can
            reduce it over a region mask. Approximate at a region boundary: each map value pools a
            ``window_size`` neighbourhood, which bleeds across the edge.

    Returns:
        The mean SSIM (scalar tensor), or the SSIM map when ``return_map``.
    """
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    sigma = 1.5
    gauss = torch.exp(
        -torch.arange(window_size, dtype=pred.dtype, device=pred.device).sub(window_size // 2).pow(2)
        / (2 * sigma**2)
    )
    gauss = gauss / gauss.sum()
    window_2d = torch.outer(gauss, gauss)
    window = window_2d.unsqueeze(0).unsqueeze(0).expand(pred.shape[1], 1, window_size, window_size)

    padding = window_size // 2

    mu1 = F.conv2d(pred, window, padding=padding, groups=pred.shape[1])
    mu2 = F.conv2d(target, window, padding=padding, groups=target.shape[1])

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=padding, groups=pred.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=padding, groups=target.shape[1]) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=padding, groups=pred.shape[1]) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    return ssim_map if return_map else ssim_map.mean()


def compute_lpips(pred: Tensor, target: Tensor, net: str = "alex") -> Tensor:
    """Compute LPIPS (Learned Perceptual Image Patch Similarity) between images.

    Args:
        pred: Predicted images, ``(B, C, H, W)`` or ``(C, H, W)``, values in ``[0, 1]``.
        target: Target images, same shape as ``pred``.
        net: LPIPS backbone (``alex``, ``vgg`` or ``squeeze``).

    Returns:
        The mean LPIPS distance (scalar tensor, lower is better).

    Raises:
        ImportError: If the ``lpips`` package is not installed.
    """
    if net not in _lpips_models:
        try:
            import lpips

            _lpips_models[net] = lpips.LPIPS(net=net, verbose=False)
            _lpips_models[net].eval()
        except ImportError as err:
            raise ImportError("lpips package required. Install with: pip install lpips") from err

    lpips_model = _lpips_models[net].to(pred.device)

    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    # LPIPS expects values in [-1, 1]
    pred_scaled = pred * 2 - 1
    target_scaled = target * 2 - 1

    with torch.no_grad():
        lpips_val = lpips_model(pred_scaled, target_scaled)

    return lpips_val.mean()
