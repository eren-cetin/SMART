"""Config-driven metric accumulation shared by every evaluation task.

One MetricSuite per task collects three independent families over a stream of scenes, each switched by
the `metrics` Hydra group (configs/metrics/*.yaml); a disabled family is never loaded:

  * `reference`    -- frame-aligned decoded-pixel PSNR/SSIM/LPIPS (video_metrics), optionally also
    over the masks.REGIONS named in `reference.masked_regions` (PSNR and SSIM only)
  * `latent`       -- PSNR in the model's own space, from a per-frame MSE the task already has
  * `distribution` -- FID/FVD (FrechetAccumulator), the only valid family once a rollout stops
    reconstructing

The headline `psnr` is the PSNR of the pooled mean MSE (DFoT's convention); `psnr_frame_avg`
(reference, MilliVid's convention) and `psnr_avg_per_frame` (latent) are the mean of per-frame dB.
A suite holds one entry per named curve (e.g. the DiT's `gen` and the memory's `coarse` draft).

Output schema, identical for every task (aggregate; the per-scene payload is the same shape for a
single scene, plus ``scene`` / ``num_frames``)::

    {"episodes": 64,
     "curves": {"<curve>": {"reference":    {"mean": {...}, "per_frame": {...},
                                             "masked": {"<region>": {"mean": {"psnr", "ssim",
                                                                             "coverage"},
                                                                     "per_frame": {...}}}},
                            "latent":       {"mean": {...}, "per_frame": {...}},
                            "distribution": {"fid": ..., "fvd": ..., "n_fvd_clips": ...}}}}
"""

from __future__ import annotations

import numpy as np

from src.logger.json_utils import metric_block
from src.metrics.frechet import FrechetAccumulator
from src.metrics.masks import region_masks
from src.metrics.psnr import psnr_from_mse
from src.metrics.video_metrics import per_frame_video_metrics

REFERENCE_KEYS = ("psnr", "ssim", "lpips")
REFERENCE_PEAK = 1.0  # decoded frames are 0-1 RGB


def _psnr_of_pooled_mse(mse_arrays) -> float:
    """Return the PSNR of the pooled mean MSE (one log at the end), the DFoT / torchmetrics convention.

    DFoT's ``VideoMetric`` accumulates the sum of squared errors and an element count across every
    update, then applies ``10*log10(peak^2 / (SSE/N))`` once.
    """
    pooled = np.concatenate([np.asarray(a).ravel() for a in mse_arrays])
    return psnr_from_mse(float(np.nanmean(pooled)), max_val=REFERENCE_PEAK)


def _psnr_of_weighted_mse(mse_arrays, count_arrays) -> float:
    """Return the masked counterpart of `_psnr_of_pooled_mse`, weighted by kept-element count.

    The unmasked pool can average per-frame MSE evenly only because every frame contributes the same
    number of elements. Under a mask they do not, so the pooled MSE is ``sum(mse*n) / sum(n)``;
    otherwise a frame that barely touches the region would count as much as a fully covered one.
    """
    mse = np.concatenate([np.asarray(a).ravel() for a in mse_arrays])
    cnt = np.concatenate([np.asarray(a).ravel() for a in count_arrays])
    ok = (cnt > 0) & np.isfinite(mse)
    if not ok.any():
        return float("nan")

    return psnr_from_mse(float((mse[ok] * cnt[ok]).sum() / cnt[ok].sum()), max_val=REFERENCE_PEAK)


def _weighted_mean(values, count_arrays) -> float:
    """Return the count-weighted mean of a per-frame masked quantity (SSIM), skipping empty frames."""
    v = np.concatenate([np.asarray(a).ravel() for a in values])
    cnt = np.concatenate([np.asarray(a).ravel() for a in count_arrays])
    ok = (cnt > 0) & np.isfinite(v)
    return float((v[ok] * cnt[ok]).sum() / cnt[ok].sum()) if ok.any() else float("nan")


class _Curve:
    """Per-curve accumulators. Absent families stay None so their keys never reach the output."""

    def __init__(self, frechet: FrechetAccumulator | None):
        self.frechet = frechet
        self.ref: list[dict[str, np.ndarray]] = []  # per-scene (T,) reference arrays
        self.lat: list[np.ndarray] = []  # per-scene (T,) latent MSE
        # Last frechet reduce. compute() is collective under DDP, so summary_str must reuse this:
        # a second call from rank 0 alone deadlocks every other rank.
        self.frechet_out: dict | None = None


class MetricSuite:
    """Accumulate the enabled metric families across scenes, then reduce once.

    Args:
        cfg_metrics: The resolved ``metrics`` config block.
        device: Device the metric backbones run on.
        curves: Names of the prediction streams being scored against one ground truth.
        pixel_space: True for a 0-1 RGB run, which sets the latent PSNR peak to 1.0 instead of 2.0.
        context_frames: Leading frames copied from ground truth rather than generated; excluded from
            FID and overwritten with GT before FVD, following DFoT.

    Attributes:
        curves: The curve names, in the order given.
    """

    def __init__(
        self,
        cfg_metrics,
        device: str,
        *,
        curves: tuple[str, ...] = ("main",),
        pixel_space: bool = False,
        context_frames: int = 0,
    ):
        get = cfg_metrics.get if cfg_metrics is not None else (lambda _k, d=None: d)
        self._ref_cfg = get("reference", None) or {}
        self._lat_cfg = get("latent", None) or {}
        dist = get("distribution", None) or {}

        self.want_ref = bool(self._ref_cfg.get("enable", False))
        self.want_lat = bool(self._lat_cfg.get("enable", False))
        self.want_dist = bool(dist.get("enable", False))
        self.per_frame = bool(self._ref_cfg.get("per_frame", True))
        # Visibility regions to additionally score the reference family over. Empty (or data that
        # carries no seen_mask) adds no "masked" block to the payload.
        self.masked_regions = tuple(self._ref_cfg.get("masked_regions", None) or ())
        self.peak = 1.0 if pixel_space else 2.0
        self.curves = tuple(curves)

        self._c = {
            name: _Curve(
                FrechetAccumulator(
                    device=device,
                    clip_len=int(dist.get("clip_len", 16)),
                    clip_stride=dist.get("clip_stride", None),
                    fid=bool(dist.get("fid", True)),
                    fvd=bool(dist.get("fvd", True)),
                    context_frames=context_frames,
                    batch_clips=int(dist.get("batch_clips", 16)),
                )
                if self.want_dist
                else None
            )
            for name in self.curves
        }
        self.device = device

    @classmethod
    def from_cfg(cls, cfg, device: str, **kw) -> MetricSuite:
        """Build from a task config's ``metrics`` block.

        Always returns a suite: an all-disabled config yields empty curve blocks and
        ``needs_decode == False``, so call sites never need a None guard.
        """
        return cls(cfg.get("metrics", None), device, **kw)

    @property
    def any_enabled(self) -> bool:
        """True when at least one metric family is enabled."""
        return self.want_ref or self.want_lat or self.want_dist

    @property
    def needs_decode(self) -> bool:
        """True when a family consumes decoded pixels, so the caller must run the VAE decode."""
        return self.want_ref or self.want_dist

    def update_video(self, curve: str, pred, target, mask_codes=None) -> dict[str, np.ndarray]:
        """Score one scene's decoded ``(T, 3, H, W)`` uint8 pair and return its per-frame arrays.

        ``mask_codes`` is the scene's ``(T, h, w)`` ``seen_mask`` for the same frames as ``pred``;
        given one, the configured masks.REGIONS are scored alongside the
        whole-frame numbers. Sets without a mask pass None.
        """
        c = self._c[curve]
        m: dict[str, np.ndarray] = {}

        if self.want_ref:
            masks = None
            if mask_codes is not None and self.masked_regions:
                # Frames are square; height is shape[2] channels-first, shape[1] channels-last.
                shp = tuple(pred.shape)
                masks = region_masks(mask_codes, int(shp[2] if shp[1] == 3 else shp[1]), self.masked_regions)

            m = per_frame_video_metrics(
                pred,
                target,
                self.device,
                lpips_net=str(self._ref_cfg.get("lpips_net", "alex")),
                with_lpips=bool(self._ref_cfg.get("lpips", True)),
                masks=masks,
            )
            c.ref.append(m)

        if c.frechet is not None:
            c.frechet.update(pred, target)

        return m

    def update_latent(self, curve: str, mse_per_frame) -> None:
        """Record one scene's ``(T,)`` model-space MSE, computed by the caller."""
        if self.want_lat:
            self._c[curve].lat.append(np.asarray(mse_per_frame))

    def _ref_block(self, acc: list[dict[str, np.ndarray]]) -> dict | None:
        """Reduce the reference family: SSIM/LPIPS as the mean of per-episode means, PSNR pooled."""
        keys = [k for k in REFERENCE_KEYS if self._ref_cfg.get(k, True)]
        if not acc or not keys:
            return None

        block: dict = {
            "mean": {k: round(float(np.nanmean([np.nanmean(e[k]) for e in acc])), 4) for k in keys}
        }
        if "psnr" in keys:
            block["mean"]["psnr"] = round(_psnr_of_pooled_mse([e["mse"] for e in acc]), 4)
            # Mean of per-frame dB; never smaller than the pooled value (Jensen).
            block["mean"]["psnr_frame_avg"] = round(
                float(np.nanmean(np.concatenate([e["psnr"] for e in acc]))), 4
            )

        if self.per_frame:
            # Episodes of different lengths cannot be stacked into one curve; the means above still hold.
            pf = {
                k: [round(float(v), 4) for v in np.nanmean(np.stack([e[k] for e in acc], 0), 0)]
                for k in keys
                if len({e[k].shape[0] for e in acc}) == 1
            }
            if "psnr" in pf:  # per frame index: PSNR of the across-episode mean MSE, same convention
                mean_mse = np.nanmean(np.stack([e["mse"] for e in acc], 0), 0)
                pf["psnr"] = [round(psnr_from_mse(float(v), max_val=REFERENCE_PEAK), 4) for v in mean_mse]

            if pf:
                block["per_frame"] = pf

        if (masked := self._masked_block(acc)) is not None:
            block["masked"] = masked

        return block

    def _masked_block(self, acc: list[dict[str, np.ndarray]]) -> dict | None:
        """Reduce per-region PSNR / SSIM / coverage over the visibility masks, when they were recorded.

        Only PSNR and SSIM appear: PSNR restricts exactly, SSIM approximately (window bleed at the
        region edge), while LPIPS and FID/FVD pool features over the whole frame and have no
        meaningful restriction. ``coverage`` is the mean kept fraction of the frame, needed to
        interpret a thin region such as ``unseen``.
        """
        present = [r for r in self.masked_regions if acc and f"n@{r}" in acc[0]]
        if not present:
            return None

        want_ssim = bool(self._ref_cfg.get("ssim", True))
        denom = float(np.sum([np.sum(e["n@frame"]) for e in acc]))
        out: dict = {}
        for r in present:
            cnt = [e[f"n@{r}"] for e in acc]
            mean: dict = {"psnr": round(_psnr_of_weighted_mse([e[f"mse@{r}"] for e in acc], cnt), 4)}
            # The per-frame-average convention restricted to the region: mean of per-frame region
            # PSNR over the frames where the region is non-empty (mse@r is NaN elsewhere).
            region_mse = np.concatenate([e[f"mse@{r}"] for e in acc])
            region_mse = region_mse[np.isfinite(region_mse)]
            mean["psnr_frame_avg"] = (
                round(
                    float(np.mean([psnr_from_mse(float(v), max_val=REFERENCE_PEAK) for v in region_mse])),
                    4,
                )
                if region_mse.size
                else None
            )
            if want_ssim:
                mean["ssim"] = round(_weighted_mean([e[f"ssim@{r}"] for e in acc], cnt), 4)

            mean["coverage"] = round(float(np.sum([np.sum(c) for c in cnt])) / denom, 4) if denom else 0.0
            block: dict = {"mean": mean}

            if self.per_frame and len({c.shape[0] for c in cnt}) == 1:
                # Per frame index: PSNR of the across-episode count-weighted MSE, same convention.
                mse_f = np.stack([e[f"mse@{r}"] for e in acc], 0)
                cnt_f = np.stack(cnt, 0)
                frame_f = np.stack([e["n@frame"] for e in acc], 0)
                pf: dict = {
                    "psnr": [
                        round(_psnr_of_weighted_mse([mse_f[:, i]], [cnt_f[:, i]]), 4)
                        for i in range(mse_f.shape[1])
                    ],
                    "coverage": [
                        round(float(cnt_f[:, i].sum() / frame_f[:, i].sum()), 4)
                        for i in range(cnt_f.shape[1])
                    ],
                }
                if want_ssim:
                    ssim_f = np.stack([e[f"ssim@{r}"] for e in acc], 0)
                    pf["ssim"] = [
                        round(_weighted_mean([ssim_f[:, i]], [cnt_f[:, i]]), 4)
                        for i in range(ssim_f.shape[1])
                    ]

                block["per_frame"] = pf

            out[r] = block

        return out

    def _lat_block(self, acc: list[np.ndarray]) -> dict | None:
        """Reduce the latent family: PSNR of the mean MSE, not the mean of the per-frame PSNRs."""
        if not acc:
            return None

        # Episodes of different lengths cannot be stacked into one curve: they pool frame by frame and
        # get no per-frame block, as in the reference block.
        same_length = len({a.shape[0] for a in acc}) == 1
        stacked = np.stack(acc, 0) if same_length else np.concatenate(acc)  # (n_ep, T), or every frame
        block: dict = {"mean": {"psnr": psnr_from_mse(float(np.nanmean(stacked)), max_val=self.peak)}}
        # Mean of per-frame dB (see the module docstring).
        _pf_db = [psnr_from_mse(float(v), max_val=self.peak) for v in np.asarray(stacked).ravel()]
        _pf_db = [v for v in _pf_db if np.isfinite(v)]
        if _pf_db:
            block["mean"]["psnr_avg_per_frame"] = round(float(np.mean(_pf_db)), 4)
        if self.per_frame and same_length:
            pf = [psnr_from_mse(float(v), max_val=self.peak) for v in np.nanmean(stacked, 0)]
            block["per_frame"] = {"psnr": [None if not np.isfinite(v) else round(float(v), 3) for v in pf]}

        return block

    def state(self) -> dict:
        """Return everything `compute()` reduces, per curve.

        Per-scene reference / latent arrays and the Frechet sufficient statistics; merging these
        across shards (`load_merged`) reproduces the single-process payload exactly.
        """
        return {
            name: {
                "ref": c.ref,
                "lat": c.lat,
                "frechet": None if c.frechet is None else c.frechet.state(),
            }
            for name, c in self._c.items()
        }

    def load_merged(self, states: list[dict]) -> None:
        """Replace the accumulators with the union of shard `state()` dicts, in the given order."""
        for name, c in self._c.items():
            parts = [s[name] for s in states if name in s]
            c.ref = [a for p in parts for a in p["ref"]]
            c.lat = [a for p in parts for a in p["lat"]]
            if c.frechet is not None:
                c.frechet.load_summed([p["frechet"] for p in parts if p["frechet"]])

    def compute(self, **extras) -> dict:
        """Reduce every curve to the output payload; ``extras`` land beside ``curves``."""
        out: dict = {**extras, "curves": {}}
        for name, c in self._c.items():
            blocks = {}
            if (ref := self._ref_block(c.ref)) is not None:
                blocks["reference"] = ref
            if (lat := self._lat_block(c.lat)) is not None:
                blocks["latent"] = lat
            if c.frechet is not None:
                c.frechet_out = c.frechet.compute()
                blocks["distribution"] = c.frechet_out

            out["curves"][name] = blocks

        return out

    def scene_report(self, scene: str, per_scene: dict[str, dict[str, np.ndarray]]) -> dict:
        """Build a per-scene payload in the aggregate's shape: ``{curve: {reference: {mean, per_frame}}}``."""
        keys = tuple(k for k in REFERENCE_KEYS if self._ref_cfg.get(k, True))
        curves: dict = {}
        n_frames = 0
        for name, m in per_scene.items():
            if not m:
                continue

            n_frames = max(n_frames, int(len(m[keys[0]])))
            block = metric_block(m, keys, per_frame=self.per_frame)
            if "psnr" in keys:  # same pooled convention as the aggregate, over this scene's frames
                block["mean"]["psnr"] = round(_psnr_of_pooled_mse([m["mse"]]), 4)
                block["mean"]["psnr_frame_avg"] = round(float(np.nanmean(m["psnr"])), 4)

            if (masked := self._masked_block([m])) is not None:
                block["masked"] = masked

            curves[name] = {"reference": block}

        return {"scene": scene, "num_frames": n_frames, "curves": curves}

    def summary_str(self) -> str:
        """Return one log line per curve, plus one per visibility region."""
        lines = []
        for name, c in self._c.items():
            parts = []
            ref = self._ref_block(c.ref)
            if ref is not None:
                parts.append(" ".join(f"{k} {v:.4g}" for k, v in ref["mean"].items()))
            if (lat := self._lat_block(c.lat)) is not None:
                parts.append(f"latent_psnr {lat['mean']['psnr']:.3f}")
            if c.frechet is not None:
                # Reuse compute()'s result (see _Curve.frechet_out). Reducing again here would
                # deadlock a DDP run, since this runs on rank 0 only.
                fr = c.frechet_out if c.frechet_out is not None else c.frechet.compute()
                parts.append(FrechetAccumulator.summary_str(fr))

            lines.append(f"{name}\t" + "\t".join(parts))
            # One indented line per visibility region.
            for region, blk in (ref or {}).get("masked", {}).items():
                stats = " ".join(f"{k} {v:.4g}" for k, v in blk["mean"].items())
                lines.append(f"  @{region}\t{stats}")

        return "\n".join(lines)
