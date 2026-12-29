# LOCAL EDIT: upstream imports all eight backbones eagerly, which drags in pyiqa (MUSIQ) and makes
# even FVD unimportable when the VBench extras are absent. PEP 562 keeps the same public names but
# defers each import until the attribute is actually touched.
_MODULES = {
    "I3D": ".i3d",
    "MotionExtractor": ".motion_extractor",
    "CLIP": ".clip",
    "DINO": ".dino",
    "LAION": ".laion",
    "MUSIQ": ".musiq",
    "RAFT": ".raft",
    "AMT_S": ".amt",
}

__all__ = list(_MODULES)


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(_MODULES[name], __name__), name)


def __dir__() -> list[str]:
    return sorted(__all__)
