"""Select evaluation episodes by MilliVid's official test keys instead of by stream position.

The streaming loaders yield episodes in tar order with a flat ``__key__`` (``"0000123"``), while
MilliVid's filtered ``index.json`` names them ``<chunk>/<ep>``. A root converted from the whole
``test_images`` tree numbers episode ``i`` as ``chunk * 1000 + ep``, so the mapping is arithmetic. A
root converted from a partial raw tree (e.g. only the officially filtered episodes) numbers by position
in its own manifest instead, and needs the explicit map that manifest defines.

Selecting by key rather than position lets two eval tasks, two roots and a resumed run agree on the
episode set, which per-band FID / FVD requires, since those pool over whichever episodes ran.
"""

from __future__ import annotations

import json
from pathlib import Path


def load_keys(path) -> set[str] | None:
    """Return the official ``<chunk>/<ep>`` keys of an ``index.json``; None (no path) accepts every episode."""
    if not path:
        return None
    keys = set(json.loads(Path(path).read_text()))
    assert keys, f"no keys in {path}"
    return keys


def load_scene_map(path) -> dict[str, str] | None:
    """Return the ``{flat scene id: "<chunk>/<ep>"}`` map of a root whose numbering is not arithmetic."""
    if not path:
        return None
    m = json.loads(Path(path).read_text())
    assert m, f"no entries in {path}"
    return {str(k): str(v) for k, v in m.items()}


def scene_key(scene: str, scene_map: dict[str, str] | None = None) -> str:
    """Return a flat scene id's official key, from ``scene_map`` when given, else ``chunk * 1000 + ep``."""
    if scene_map is not None:
        key = scene_map.get(str(scene))
        assert key is not None, f"scene {scene} is not in the scene map"
        return key
    i = int(scene)
    return f"{i // 1000:03d}/{i % 1000:03d}"
