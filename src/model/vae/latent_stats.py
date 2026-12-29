"""Wan-VAE latent whitening statistics.

These normalize the encoder's ``mu`` for downstream models. They are not part of the
autoencoder: ``encode`` applies ``(mu - mean) / std`` and ``decode`` inverts it, so they cancel
and reconstruction quality is invariant to the choice. What they set is the numerical scale of
the stored latents, which matters to a diffusion noise schedule that assumes unit variance.

They are therefore part of the dataset contract: latents written with one pair are only
decodable with that same pair. A finetuned encoder needs its own, measured with
``src/model/vae/measure_latent_stats.py`` and carried alongside the checkpoint
in the ``model/vae`` config group.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor

__all__ = [
    "LATENT_MEAN",
    "LATENT_STD",
    "STATS_BY_CHECKPOINT",
    "latent_scale",
    "resolve_latent_stats",
]

# Stock Wan2.1 VAE statistics, as shipped in wan/modules/vae.py.
LATENT_MEAN = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)  # fmt: skip
LATENT_STD = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)  # fmt: skip

# An earlier maze VAE finetune (not part of the release), measured over 1024 windows of 401 frames
# (src/model/vae/measure_latent_stats.py).
FT_MAZE64_MEAN = (
    -0.0664, 0.2024, 0.0913, -0.0523, 0.0380, 0.0102, 0.1963, -0.1190,
    0.1018, 0.0528, 0.1087, -0.2205, -0.1135, 0.0460, 0.0336, -0.0335,
)  # fmt: skip
FT_MAZE64_STD = (
    0.9084, 0.7608, 0.9209, 1.0611, 0.6640, 0.7826, 0.9347, 0.8741,
    0.9702, 0.8514, 0.8888, 0.7532, 0.7833, 0.7178, 0.9195, 0.8383,
)  # fmt: skip

# The maze VAE (checkpoints/maze/vae.pt), measured over 1024 windows of 401 frames of the clean
# maze render (src/model/vae/measure_latent_stats.py). Mirrors
# configs/model/vae/finetuned_maze64_clean.yaml.
FT_MAZE64_CLEAN_MEAN = (
    -0.0115, 0.1137, 0.0714, -0.0354, 0.0099, 0.0056, 0.1210, -0.0833,
    0.0528, 0.0520, 0.1161, -0.1393, -0.0517, 0.0431, 0.0232, -0.0096,
)  # fmt: skip
FT_MAZE64_CLEAN_STD = (
    0.8517, 0.7874, 0.8968, 1.0587, 0.7103, 0.8047, 0.9304, 0.8425,
    0.9530, 0.8239, 0.8476, 0.8134, 0.8267, 0.7158, 0.8728, 0.8516,
)  # fmt: skip

# A Wan-VAE Minecraft finetune (not part of the release; the released Minecraft pipeline uses the
# MilliVid autoencoder), measured over 1024 windows of 301 frames at 128x128.
FT_MINECRAFT128_MEAN = (
    -0.0226, 0.0109, 0.0139, -0.0113, -0.0231, 0.0003, 0.0343, 0.0109,
    0.0102, -0.0037, 0.0383, -0.0166, -0.0200, -0.0018, 0.0065, -0.0060,
)  # fmt: skip
FT_MINECRAFT128_STD = (
    0.8855, 0.8961, 0.9698, 1.0449, 0.8944, 0.9443, 1.0487, 0.8993,
    0.9639, 0.9510, 0.9268, 0.9113, 0.9094, 0.8387, 0.9256, 0.9291,
)  # fmt: skip

# The stats belong to the checkpoint, so they are recoverable from its path alone. Keyed on the
# basename: paths carry ${oc.env:PWD} and differ between machines, and the stock 14B / 1.3B snapshots
# ship the same blob under one name. `(None, None)` = the stock constants above.
STATS_BY_CHECKPOINT: dict[str, tuple] = {
    "Wan2.1_VAE.pth": (None, None),
    "Wan2.1_VAE_ft_maze64_step020000.pth": (FT_MAZE64_MEAN, FT_MAZE64_STD),
    "Wan2.1_VAE_ft_maze64_clean_step040000.pth": (FT_MAZE64_CLEAN_MEAN, FT_MAZE64_CLEAN_STD),
    "vae.pt": (FT_MAZE64_CLEAN_MEAN, FT_MAZE64_CLEAN_STD),  # its release name, checkpoints/maze/vae.pt
    "Wan2.1_VAE_ft_minecraft128_step050000.pth": (FT_MINECRAFT128_MEAN, FT_MINECRAFT128_STD),
}


def _effective(v, fallback: tuple) -> tuple:
    """Expand ``None`` / a scalar / a sequence to the per-channel tuple it denotes."""
    if v is None:
        return tuple(fallback)
    if hasattr(v, "__len__"):
        return tuple(float(x) for x in v)

    return (float(v),) * len(fallback)


def resolve_latent_stats(vae_path, mean=None, std=None) -> tuple:
    """Return the ``(mean, std)`` the latents at ``vae_path`` were written with.

    Explicit stats win, but are verified against :data:`STATS_BY_CHECKPOINT` when the checkpoint is
    known, which catches a caller that overrides ``vae_path`` and inherits the previous
    checkpoint's stats.

    Args:
        vae_path: Checkpoint path; only its basename is consulted.
        mean: Per-channel mean, a scalar, or ``None`` to resolve from the registry.
        std: As ``mean``.

    Returns:
        ``(mean, std)`` ready for ``load_vae``; ``None`` entries mean the stock constants.

    Raises:
        KeyError: If the checkpoint is not registered and no stats were supplied.
        ValueError: If the supplied stats contradict the registry for this checkpoint.
    """
    name = Path(str(vae_path)).name
    known = STATS_BY_CHECKPOINT.get(name)

    if mean is None and std is None:
        if known is None:
            raise KeyError(
                f"no latent stats for VAE checkpoint {name!r}. Add it to "
                f"STATS_BY_CHECKPOINT (known: {sorted(STATS_BY_CHECKPOINT)}) or pass mean=/std= "
                "measured with src/model/vae/measure_latent_stats.py"
            )

        return known

    if known is not None:
        for label, got, want, fallback in (
            ("mean", mean, known[0], LATENT_MEAN),
            ("std", std, known[1], LATENT_STD),
        ):
            g, w = _effective(got, fallback), _effective(want, fallback)
            if len(g) != len(w) or not all(
                math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) for a, b in zip(g, w, strict=True)
            ):
                raise ValueError(
                    f"latent_{label} contradicts the registry for {name!r}: got {g[:4]}..., "
                    f"expected {w[:4]}.... A run that overrides vae_path must clear the "
                    "inherited latent_mean/latent_std (or pass the new checkpoint's own)."
                )

    return mean, std


def latent_scale(device, dtype=torch.float32, mean=None, std=None) -> list[Tensor]:
    """Return ``[mean, 1/std]`` in the layout ``WanVAE_.encode``/``decode`` expect.

    Args:
        device: Device of the returned tensors.
        dtype: Dtype of the returned tensors.
        mean: Per-channel means; ``None`` uses the stock :data:`LATENT_MEAN`. A scalar
            broadcasts to every channel, so ``0.0`` means "no re-centering".
        std: Per-channel stds; ``None`` uses the stock :data:`LATENT_STD`.

    Raises:
        ValueError: If the stats do not have one entry per latent channel.
    """
    n = len(LATENT_MEAN)
    m = LATENT_MEAN if mean is None else mean
    s = LATENT_STD if std is None else std
    mt = torch.as_tensor(list(m) if hasattr(m, "__len__") else [float(m)] * n, device=device, dtype=dtype)
    st = torch.as_tensor(list(s) if hasattr(s, "__len__") else [float(s)] * n, device=device, dtype=dtype)
    if mt.numel() != n or st.numel() != n:
        raise ValueError(f"latent stats must have {n} channels; got mean {mt.numel()}, std {st.numel()}")

    return [mt, 1.0 / st]
