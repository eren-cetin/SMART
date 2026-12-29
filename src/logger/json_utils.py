"""JSON-ready builders for evaluation metric reports.

The payload every evaluation task writes is assembled by :class:`src.metrics.suite.MetricSuite`
(``compute`` for the aggregate, ``scene_report`` for one scene); this module holds the formatting
helper they share.
"""

from __future__ import annotations

import numpy as np


def metric_block(
    m: dict[str, np.ndarray],
    keys: tuple[str, ...] = ("psnr", "ssim", "lpips"),
    per_frame: bool = True,
) -> dict:
    """Build the mean (and optional per-frame) block for one metric dict of ``(T,)`` arrays.

    Args:
        m: Metric name -> per-frame array.
        keys: Which metrics to emit, in order. Names absent from ``m`` are skipped.
        per_frame: Include the full per-frame lists alongside the means.
    """
    present = [k for k in keys if k in m]
    block: dict = {"mean": {k: round(float(np.nanmean(m[k])), 4) for k in present}}
    if per_frame:
        block["per_frame"] = {k: [round(float(v), 4) for v in m[k]] for k in present}

    return block
