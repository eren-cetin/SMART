"""Visibility regions for the reverse-leg recall evaluation.

The retrieval evaluation sets carry a per-frame `seen_mask` that labels every pixel against what the
episode's forward leg observed, separating recall of a surface the memory holds from invention of one
it never saw. Codes (`seen_mask_codes` in `dataset.json`, reference leg `fwd`)::

    0  unseen       -- surface the forward leg never saw
    1  seen         -- surface it saw
    2  no_geometry  -- sky / border, no surface at all

`seen` includes sky (the complement of `unseen`). `seen_surface` and `unseen` are the like-for-like
pair (both real surfaces); `geometry` is their union, the whole frame minus sky.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

UNSEEN, SEEN, NO_GEOMETRY = 0, 1, 2

# Region name -> the codes it keeps. Order is the reporting order.
REGIONS: dict[str, tuple[int, ...]] = {
    "seen": (SEEN, NO_GEOMETRY),  # sky included: complement of `unseen`, not a surface-only region
    "unseen": (UNSEEN,),
    "seen_surface": (SEEN,),  # sky dropped, so it compares like-for-like against `unseen`
    "geometry": (UNSEEN, SEEN),
}


def region_masks(codes, size: int, regions=("seen",)) -> dict[str, torch.Tensor]:
    """Expand ``seen_mask`` codes into per-region boolean masks on the decoded pixel grid.

    Args:
        codes: ``(T, H, W)`` uint8 mask codes for the frames being scored.
        size: Side length of the decoded frames the masks are applied to. The codes are
            nearest-upsampled to it, which for the usual 64 -> 256 is an exact 4x block
            replication, so the mask itself gains no interpolation artifacts.
        regions: Which REGIONS entries to build.

    Returns:
        ``{region: (T, 1, size, size) bool}``, ready to broadcast over a ``(T, 3, H, W)`` frame
        stack.

    Raises:
        KeyError: If a name is not in REGIONS.
        ValueError: If ``codes`` is not ``(T, H, W)``.
    """
    c = torch.as_tensor(codes)
    if c.ndim != 3:
        raise ValueError(f"expected (T, H, W) mask codes, got shape {tuple(c.shape)}")

    if c.shape[-1] != size or c.shape[-2] != size:
        c = F.interpolate(c[:, None].float(), size=(size, size), mode="nearest")[:, 0].to(c.dtype)

    out = {}
    for name in regions:
        keep = REGIONS[name]
        m = torch.zeros_like(c, dtype=torch.bool)
        for code in keep:
            m |= c == code

        out[name] = m[:, None]

    return out
