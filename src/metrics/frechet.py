"""FID / FVD accumulation over decoded videos, on DFoT's metric implementations.

Wraps the vendored DFoT metrics (src/metrics/dfot) for uint8 `(T, 3, H, W)` videos handed over one
scene at a time. Each video is split into fixed-length clips (the StyleGAN-V "FVD16" convention), each
clip one FVD sample, so tens of episodes still give a usable covariance. FID needs `torch-fidelity`;
without it FVD still runs and `fid` comes back None. The preprocessing follows DFoT's VideoMetric.

Note:
    These numbers compare models evaluated on an identical scene set with an identical clip protocol;
    they are not comparable to published FVDs, which use different resolutions, clip lengths and
    reference sets.
"""

from __future__ import annotations

from functools import cache

import torch

from src.metrics.dfot.video.fid import FrechetInceptionDistance
from src.metrics.dfot.video.fvd import FrechetVideoDistance
from src.metrics.dfot.video.shared_registry import SharedVideoMetricModelRegistry
from src.metrics.dfot.video.types import VideoMetricModelType
from src.metrics.video_metrics import _to_bchw01

I3D_MIN_FRAMES = 9  # below this the I3D torchscript rejects the clip; DFoT edge-pads up to it
# The additive (dist_reduce_fx="sum") states of both Frechet metrics: what a shard merge sums.
FRECHET_STATS = (
    "real_features_sum",
    "real_features_cov_sum",
    "real_features_num_samples",
    "fake_features_sum",
    "fake_features_cov_sum",
    "fake_features_num_samples",
)


@cache
def _registry(device: str) -> SharedVideoMetricModelRegistry:
    """Return the backbone set of a device, shared so several accumulators load I3D once."""
    return SharedVideoMetricModelRegistry().to(device)


class FrechetAccumulator:
    """Accumulate FID (per frame) and FVD (per clip) across scenes, then reduce once.

    Args:
        device: Device the feature extractors run on.
        clip_len: Frames per FVD sample. 16 is the StyleGAN-V "FVD16" convention.
        clip_stride: Hop between consecutive clips. Equal to ``clip_len`` = non-overlapping; a
            trailing remainder shorter than ``clip_len`` is dropped.
        fid: Compute FID. Disabled with a warning if ``torch-fidelity`` is missing.
        fvd: Compute FVD.
        context_frames: Leading frames that were copied from ground truth rather than generated.
            Following DFoT they are overwritten with GT before the FVD pass and excluded from FID.
        batch_clips: Clips per I3D forward.

    Attributes:
        clip_len: As passed.
        context_frames: As passed.
    """

    def __init__(
        self,
        device: str = "cuda",
        clip_len: int = 16,
        clip_stride: int | None = None,
        fid: bool = True,
        fvd: bool = True,
        context_frames: int = 0,
        batch_clips: int = 16,
    ):
        self.device = device
        self.clip_len = int(clip_len)
        self.clip_stride = int(clip_stride) if clip_stride else int(clip_len)
        self.context_frames = int(context_frames)
        self.batch_clips = int(batch_clips)

        self.registry = _registry(device)
        self.n_clips = 0
        self.n_frames = 0

        # Indexing the registry registers the backbone; that happens lazily, so it lands on CPU and
        # has to be moved here. Doing it eagerly also surfaces a missing extractor now, not mid-run.
        self.fvd = None
        if fvd:
            self.registry[VideoMetricModelType.I3D].to(device)
            self.fvd = FrechetVideoDistance().to(device)

        self.fid = None
        if fid:
            try:
                self.registry[VideoMetricModelType.INCEPTION_V3].to(device)
                self.fid = FrechetInceptionDistance(registry=self.registry, normalize=True).to(device)
            except ModuleNotFoundError as e:
                print(f"[frechet] FID disabled ({e}); install torch-fidelity to enable it. FVD unaffected.")

    def _clips(self, vid: torch.Tensor) -> torch.Tensor:
        """Cut ``(T, C, H, W)`` into ``(N, clip_len, C, H, W)``; whole video if it is too short."""
        t = vid.shape[0]
        if t < self.clip_len:
            return vid[None]

        starts = range(0, t - self.clip_len + 1, self.clip_stride)
        return torch.stack([vid[s : s + self.clip_len] for s in starts])

    def _i3d(self, clips: torch.Tensor) -> torch.Tensor:
        """Extract I3D features of ``(N, T, C, H, W)`` clips in [0, 1], as DFoT does."""
        if clips.shape[1] < I3D_MIN_FRAMES:  # edge-pad both ends, as DFoT does
            pad = (I3D_MIN_FRAMES + 1 - clips.shape[1]) // 2
            clips = torch.cat(
                [clips[:, :1].expand(-1, pad, -1, -1, -1), clips, clips[:, -1:].expand(-1, pad, -1, -1, -1)],
                dim=1,
            )

        x = torch.clamp(2.0 * clips - 1.0, -1.0, 1.0).permute(0, 2, 1, 3, 4).contiguous()
        out = [
            self.registry(
                VideoMetricModelType.I3D,
                x[i : i + self.batch_clips],
                rescale=False,
                resize=True,
                return_features=True,
            )
            for i in range(0, x.shape[0], self.batch_clips)
        ]
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def update(self, pred, target) -> None:
        """Add one scene's prediction/ground-truth pair.

        Args:
            pred: Generated video, ``(T, 3, H, W)`` or ``(T, H, W, 3)``, uint8 or float.
            target: Ground truth, same shape and length as ``pred``.

        Raises:
            ValueError: If the two shapes differ.
        """
        p = _to_bchw01(pred).to(self.device)
        t = _to_bchw01(target).to(self.device)
        if p.shape != t.shape:
            raise ValueError(f"pred/target shape mismatch: {tuple(p.shape)} vs {tuple(t.shape)}")

        # DFoT's guard: NaNs to 0, clamp to the unit range, force fp32 before any feature extraction.
        p, t = (torch.clamp(torch.nan_to_num(x, nan=0.0), 0.0, 1.0).float() for x in (p, t))
        c = min(self.context_frames, p.shape[0])
        if c:  # context frames were never generated, so they must not count as model output
            p[:c] = t[:c]

        if self.fvd is not None:
            fake, real = self._i3d(self._clips(p)), self._i3d(self._clips(t))
            self.fvd.update(fake, real)
            self.n_clips += fake.shape[0]

        if self.fid is not None:
            for i in range(c, p.shape[0], 64):  # per frame, context excluded
                self.fid.update(p[i : i + 64], t[i : i + 64])

            self.n_frames += p.shape[0] - c

    def compute(self) -> dict:
        """Reduce to scalars.

        Returns:
            ``{"fid", "fvd", "n_fid_frames", "n_fvd_clips", "clip_len"}``. A metric is None when it
            was disabled or saw too few samples; the counts are always present so a degenerate
            estimate is visible rather than implied.
        """
        # compute() is collective (torchmetrics all-reduces the feature states), so the >= 2 guards
        # below must decide identically on every rank; the counters are therefore reduced here too.
        n_clips, n_frames = self.n_clips, self.n_frames
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t = torch.tensor([n_clips, n_frames], dtype=torch.long, device=self.device)
            torch.distributed.all_reduce(t)
            n_clips, n_frames = int(t[0]), int(t[1])

        out: dict = {
            "fid": None,
            "fvd": None,
            "n_fid_frames": n_frames,
            "n_fvd_clips": n_clips,
            "clip_len": self.clip_len,
        }
        # A 400-dim (FVD) / 2048-dim (FID) covariance needs at least 2 samples to exist at all.
        if self.fvd is not None and n_clips >= 2:
            out["fvd"] = float(self.fvd.compute())
        elif self.fvd is not None:
            print(f"[frechet] FVD skipped: {n_clips} clip(s) accumulated, need >= 2")

        if self.fid is not None and n_frames >= 2:
            out["fid"] = float(self.fid.compute())
        elif self.fid is not None:
            print(f"[frechet] FID skipped: {n_frames} frame(s) accumulated, need >= 2")

        return out

    def state(self) -> dict:
        """Return the sufficient statistics as CPU tensors, ``{"fid": {...}, "fvd": {...}}`` (enabled only).

        Every one is registered ``dist_reduce_fx="sum"``, so summing them across shards and reducing
        once gives exactly the single-process FID/FVD; averaging per-shard values would not.
        """
        out: dict = {}
        for name, m in (("fid", self.fid), ("fvd", self.fvd)):
            if m is None:
                continue
            got = {k: getattr(m, k).detach().cpu() for k in FRECHET_STATS if hasattr(m, k)}
            assert len(got) == len(FRECHET_STATS), f"{name}: state layout changed, found {sorted(got)}"
            out[name] = got
        return out

    def load_summed(self, states: list[dict]) -> None:
        """Replace this accumulator's state with the element-wise sum of `state()` dicts."""
        for name, m in (("fid", self.fid), ("fvd", self.fvd)):
            parts = [s[name] for s in states if name in s]
            if m is None or not parts:
                continue
            merged = {
                k: sum(p[k].to(torch.float64 if p[k].is_floating_point() else p[k].dtype) for p in parts)
                for k in FRECHET_STATS
            }
            for k, v in merged.items():
                ref = getattr(m, k)
                setattr(m, k, v.to(ref.dtype).to(ref.device))
            # Set by torchmetrics inside update(), which a merged metric never calls.
            if not hasattr(m, "orig_dtype"):
                m.orig_dtype = torch.float32
            m._update_count = max(1, int(getattr(m, "_update_count", 0)))
            # compute() gates on these python counters; fake_features_num_samples counts FID frames /
            # FVD clips, which is what they track.
            n = int(merged["fake_features_num_samples"])
            if name == "fid":
                self.n_frames = n
            else:
                self.n_clips = n

    @staticmethod
    def summary_str(m: dict) -> str:
        """Format the output of `compute()` as a one-line report."""
        fid = "n/a" if m["fid"] is None else f"{m['fid']:.2f}"
        fvd = "n/a" if m["fvd"] is None else f"{m['fvd']:.2f}"
        return f"fid {fid} ({m['n_fid_frames']} frames)\tfvd{m['clip_len']} {fvd} ({m['n_fvd_clips']} clips)"
