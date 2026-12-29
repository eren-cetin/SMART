"""MilliVid's reporting bands: per-frame curves, band tables and per-band FID/FVD.

Used by the Minecraft generation task, the Minecraft baselines task and the two shard merges, which
must all band the same way for their numbers to be comparable.
"""

from __future__ import annotations

import numpy as np
import torch

from src.metrics.frechet import FrechetAccumulator

# 1-indexed from the first generated frame, as in MilliVid's band aggregation. A band is
# averaged over whatever frames exist (their last band holds 1023 frames); 769-1792 only fills on a
# 2048-frame episode.
BANDS = ((1, 64), (65, 256), (257, 768), (769, 1792))


def band_label(lo: int, hi: int) -> str:
    """Return the ``"769-1792"`` form MilliVid's ``summary.json`` keys its bands by."""
    return f"{lo}-{hi}"


def bands_of(per_frame: np.ndarray) -> dict:
    """Aggregate a per-frame curve into the reporting bands.

    A band the rollout never reached is None rather than absent, so "not measured" cannot be misread as
    "scored badly".
    """
    out: dict = {"all": float(np.nanmean(per_frame))}
    for lo, hi in BANDS:
        seg = per_frame[lo - 1 : hi]
        out[band_label(lo, hi)] = float(np.nanmean(seg)) if seg.size else None
    return out


def episode_mean_bands(curves: dict[str, list[np.ndarray]]) -> dict:
    """Band the episode mean of each per-frame curve; return ``{metric: {band: value}}``."""
    return {k: bands_of(np.nanmean(np.stack(v), axis=0)) for k, v in curves.items() if v}


def aggregate_bands(psnr_gen, psnr_draft, lowpass, ref_curves) -> dict:
    """Return the episode-mean band tables, nested `{family: {curve: {band: value}}}`.

    Args:
        psnr_gen: Per-episode latent PSNR curves of the generated frames.
        psnr_draft: Per-episode latent PSNR curves of the memory draft.
        lowpass: `{curve: [per-episode curve]}` of the low-passed PSNR.
        ref_curves: `{curve: {metric: [per-episode curve]}}` of the reference metrics.
    """
    return {
        "psnr_latent": {
            "gen": bands_of(np.nanmean(np.stack(psnr_gen), axis=0)),
            "draft": bands_of(np.nanmean(np.stack(psnr_draft), axis=0)),
        },
        "lowpass16": {k: bands_of(np.nanmean(np.stack(v), axis=0)) for k, v in lowpass.items() if v},
        "reference": {c: episode_mean_bands(d) for c, d in ref_curves.items() if d},
    }


# The only state a sharded sweep carries across processes; each is registered `dist_reduce_fx="sum"`,
# so summing them is exact. Read them as attributes: torchmetrics states are non-persistent, so
# `state_dict()` holds the feature backbone and none of the statistics (hence the assert in `state()`).
_FRECHET_STATS = (
    "real_features_sum",
    "real_features_cov_sum",
    "real_features_num_samples",
    "fake_features_sum",
    "fake_features_cov_sum",
    "fake_features_num_samples",
)


class BandFrechet:
    """FID/FVD per reporting band, pooling a band's frames across episodes.

    Unlike MilliVid's per-frame-index estimator, pooling gives band_width x episodes samples per
    estimate, so a band stays estimable at small episode counts. The bias still depends on the sample
    count, and the bands have unequal widths, so compare trends across bands rather than gaps.

    Args:
        dist_cfg: The `distribution` block of the metrics config (clip_len, clip_stride, fid, fvd,
            batch_clips); None uses the defaults.
        device: Device for the feature backbones.
        curves: Names of the curves to score, one accumulator per curve and band.
    """

    def __init__(self, dist_cfg, device: str, curves: tuple[str, ...]):
        get = dist_cfg.get if dist_cfg is not None else (lambda _k, d=None: d)
        self.curves = curves
        self._acc = {
            (c, band_label(lo, hi)): FrechetAccumulator(
                device=device,
                clip_len=int(get("clip_len", 16)),
                clip_stride=get("clip_stride", None),
                fid=bool(get("fid", True)),
                fvd=bool(get("fvd", True)),
                context_frames=0,  # the caller hands over generated frames only
                batch_clips=int(get("batch_clips", 16)),
            )
            for c in curves
            for lo, hi in BANDS
        }

    def update(self, curve: str, pred: np.ndarray, target: np.ndarray) -> None:
        """Add one episode's ``(T, 3, H, W)`` pair, split across the bands it reaches."""
        for lo, hi in BANDS:
            p, t = pred[lo - 1 : hi], target[lo - 1 : hi]
            if p.shape[0]:
                self._acc[(curve, band_label(lo, hi))].update(p, t)

    def compute(self) -> dict:
        """Return ``{curve: {metric: {band: value}}}``, sample counts included."""
        out: dict = {c: {} for c in self.curves}
        for (c, lab), acc in self._acc.items():
            for k, v in acc.compute().items():
                if k != "clip_len":
                    out[c].setdefault(k, {})[lab] = v
        return out

    def state(self) -> dict:
        """Return the accumulator state as CPU tensors, keyed ``"{curve}|{band}|{fid|fvd}"``.

        Summing these sufficient statistics across shards gives exactly the state one process would have
        reached; averaging per-shard FID values would be wrong, since the Frechet distance is not linear.
        """
        out: dict = {}
        for (c, lab), acc in self._acc.items():
            for name, m in (("fid", acc.fid), ("fvd", acc.fvd)):
                if m is None:
                    continue
                got = {k: getattr(m, k).detach().cpu() for k in _FRECHET_STATS if hasattr(m, k)}
                assert len(got) == len(_FRECHET_STATS), (
                    f"{c}|{lab}|{name}: found {sorted(got)} of {list(_FRECHET_STATS)} -- the metric's "
                    "state layout changed, and a silently empty state would make the merge meaningless"
                )
                out[f"{c}|{lab}|{name}"] = got
        return out

    def load_summed(self, states: list[dict]) -> None:
        """Replace this instance's state with the element-wise sum over ``states``."""
        for (c, lab), acc in self._acc.items():
            for name, m in (("fid", acc.fid), ("fvd", acc.fvd)):
                if m is None:
                    continue
                key = f"{c}|{lab}|{name}"
                parts = [s[key] for s in states if key in s]
                if not parts:
                    continue

                # Sum only the additive statistics; any other entry of a state file is ignored.
                names = [k for k in _FRECHET_STATS if all(k in p for p in parts)]
                assert names, f"{key}: no accumulator statistics found in the shard states"
                merged = {
                    k: sum(p[k].to(torch.float64 if p[k].is_floating_point() else p[k].dtype) for p in parts)
                    for k in names
                }
                for k, v in merged.items():
                    ref = getattr(m, k)
                    setattr(m, k, v.to(ref.dtype).to(ref.device))

                # torchmetrics sets these in update(), which a merged accumulator never calls: compute()
                # casts with `orig_dtype` and refuses a zero update count.
                if not hasattr(m, "orig_dtype"):
                    m.orig_dtype = torch.float32  # the dtype FrechetAccumulator feeds in

                m._update_count = max(1, int(getattr(m, "_update_count", 0)))
                # FrechetAccumulator.compute() gates on its own counters, not on the metric state:
                # restore them (fake_features_num_samples counts frames for FID, clips for FVD).
                n = int(merged["fake_features_num_samples"])
                if name == "fid":
                    acc.n_frames = n
                else:
                    acc.n_clips = n


def lowpass_psnr_per_frame(pred: np.ndarray, ref: np.ndarray, pool: int = 16) -> np.ndarray:
    """Return the per-frame pixel PSNR after ``pool x pool`` average pooling: the layout band.

    A sharp sample from the right posterior scores a lower full-band PSNR than a blurry MMSE estimate
    even when its layout is exactly right. Pooling removes the detail sampling is free to invent and
    keeps where things are.

    Args:
        pred: ``(T, 3, H, W)`` uint8 video.
        ref: The reference, same shape.
        pool: Pooling window in pixels.

    Returns:
        The ``(T,)`` PSNR in dB on the 0-255 scale.
    """
    t, c, h, w = pred.shape

    def _pool(v: np.ndarray) -> np.ndarray:
        return v.astype(np.float32).reshape(t, c, h // pool, pool, w // pool, pool).mean((3, 5))

    mse = ((_pool(pred) - _pool(ref)) ** 2).mean((1, 2, 3))
    return 10.0 * np.log10(255.0**2 / np.maximum(mse, 1e-10))
