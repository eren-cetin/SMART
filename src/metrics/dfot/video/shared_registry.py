from typing import Dict, List
from torch import nn, Tensor
# LOCAL EDIT (torchmetrics 1.8.2; DFoT pins 0.11.4): NoTrainLpips moved and lost its public alias.
from torchmetrics.functional.image.lpips import _NoTrainLpips as NoTrainLpips
from torchmetrics.image.fid import NoTrainInceptionV3
from src.metrics.dfot._utils import freeze_model
from src.metrics.dfot._utils import suppress_warnings
from .types import VideoMetricModelType, VideoMetricType

# LOCAL EDIT: `.models` is not imported eagerly -- its __init__ pulls in MUSIQ -> pyiqa (an optional
# dependency), which would make even FVD unimportable. Each _register branch imports only the model it needs.


class SharedVideoMetricModelRegistry(nn.ModuleDict):
    """
    A registry of video metric models. All `VideoMetric` instances share this registry to avoid redundant model loading and save GPU memory.
    """

    METRIC_TO_MODELS: Dict[VideoMetricType, List[VideoMetricModelType]] = {
        VideoMetricType.LPIPS: [VideoMetricModelType.LPIPS],
        VideoMetricType.FID: [VideoMetricModelType.INCEPTION_V3],
        VideoMetricType.FVD: [VideoMetricModelType.I3D],
        VideoMetricType.IS: [VideoMetricModelType.I3D],
        VideoMetricType.REAL_IS: [VideoMetricModelType.I3D],
        VideoMetricType.MSE: [],
        VideoMetricType.SSIM: [],
        VideoMetricType.PSNR: [],
        VideoMetricType.FVMD: [VideoMetricModelType.PIPS],
        VideoMetricType.VBENCH: [
            VideoMetricModelType.CLIP_B_32,
            VideoMetricModelType.CLIP_L_14,
            VideoMetricModelType.DINO,
            VideoMetricModelType.LAION,
            VideoMetricModelType.MUSIQ,
            VideoMetricModelType.RAFT,
            VideoMetricModelType.AMT_S,
        ],
        VideoMetricType.REAL_VBENCH: [
            VideoMetricModelType.CLIP_B_32,
            VideoMetricModelType.CLIP_L_14,
            VideoMetricModelType.DINO,
            VideoMetricModelType.LAION,
            VideoMetricModelType.MUSIQ,
            VideoMetricModelType.RAFT,
            VideoMetricModelType.AMT_S,
        ],
    }

    def __init__(self):
        super().__init__()

    def __getitem__(self, model_type: VideoMetricModelType):
        if model_type not in self:
            self._register(model_type)
        return super().__getitem__(model_type)

    def forward(self, model_type: VideoMetricModelType, *args, **kwargs) -> Tensor:
        return self[model_type](*args, **kwargs)

    def _register(self, model_type: VideoMetricModelType):
        match model_type:
            case VideoMetricModelType.LPIPS:
                with suppress_warnings():
                    self[model_type] = NoTrainLpips(net="vgg", verbose=False)
            case VideoMetricModelType.INCEPTION_V3:
                self[model_type] = NoTrainInceptionV3(
                    name="inception-v3-compat", features_list=["2048"]
                )
            case VideoMetricModelType.I3D:
                from .models.i3d import I3D

                self[model_type] = I3D()
            case VideoMetricModelType.PIPS:
                from .models.motion_extractor import MotionExtractor

                self[model_type] = MotionExtractor()
            case VideoMetricModelType.CLIP_B_32:
                from .models.clip import CLIP

                self[model_type] = CLIP("ViT-B/32")
            case VideoMetricModelType.CLIP_L_14:
                from .models.clip import CLIP

                self[model_type] = CLIP("ViT-L/14")
            case VideoMetricModelType.DINO:
                from .models.dino import DINO

                self[model_type] = DINO()
            case VideoMetricModelType.LAION:
                from .models.laion import LAION

                self[model_type] = LAION()
            case VideoMetricModelType.MUSIQ:
                from .models.musiq import MUSIQ

                self[model_type] = MUSIQ()
            case VideoMetricModelType.RAFT:
                from .models.raft import RAFT

                self[model_type] = RAFT()
            case VideoMetricModelType.AMT_S:
                from .models.amt import AMT_S

                self[model_type] = AMT_S()
            case _:
                raise ValueError(f"Unknown video metric model type: {model_type}")
        freeze_model(self[model_type])
        self[model_type].eval()

    def _register_if_not_exists(self, model_type: VideoMetricModelType):
        if model_type not in self:
            self._register(model_type)

    def register_for_metric(self, metric_type: VideoMetricType):
        for model_type in self.METRIC_TO_MODELS[metric_type]:
            self._register_if_not_exists(model_type)
