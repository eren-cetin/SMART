"""Image and video quality metrics for evaluating decoded and generated videos.

Reference metrics (image_metrics, video_metrics) score a prediction against its frame-aligned ground
truth. Distribution metrics (frechet) compare the two as sets and apply once a rollout is no longer a
reconstruction: a generated continuation may be a different plausible scene, where PSNR penalizes
valid content and rewards blur.

Which families run is set by the `metrics` Hydra group (configs/metrics/*.yaml) and consumed through
MetricSuite, the single entry point for every evaluation task.

src/metrics/dfot/ is the metric code of DFoT (Song et al., "History-Guided Video Diffusion",
arXiv:2502.06764) with local edits marked LOCAL EDIT; see THIRD_PARTY.md. FVD features come from the
StyleGAN-V I3D torchscript of the `kiwhansong/DFoT` HuggingFace repo; FID features from Inception-V3
(needs `torch-fidelity`).
"""

from .frechet import FrechetAccumulator
from .image_metrics import compute_lpips, compute_psnr, compute_ssim
from .suite import MetricSuite
from .video_metrics import per_frame_video_metrics

__all__ = [
    "compute_psnr",
    "compute_ssim",
    "compute_lpips",
    "per_frame_video_metrics",
    "FrechetAccumulator",
    "MetricSuite",
]
