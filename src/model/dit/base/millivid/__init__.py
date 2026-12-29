"""MilliVid's diffusion transformer, the backbone of the Minecraft DiT and its baselines.

MilliVid (Chandratreya, Charatan et al., arXiv 2026) generates video as multi-level latent tokens
and rolls out coarse-to-fine. The network itself is a plain DiT with two deviations from
facebookresearch/DiT, both of which this port keeps:

  * adaLN-Zero conditioning is per token, not per sample, so one forward pass can carry tokens
    at different noise levels and different pyramid levels (:mod:`.dit`);
  * position is an additive sinusoidal code built from each token's own
    ``(frame, level, height, width)`` index, rather than from sequence order (:mod:`.adaptive`).

All three released MilliVid checkpoints (``millivid_192k``, ``framepack_192k``,
``full_resolution_rollout_192k``) share this backbone at ``model_size="B"``. They differ only in
how their rollout strategy spends a fixed per-pass token budget, never in the network.

Ported from ``src/external/millivid/source/components/``, including upstream's three-way action
conditioning (:mod:`.action_encoder`). The rollout strategy is not included; this is the network
alone, and the caller owns the noise schedule, the loss and the sampler.
"""

from .action_encoder import ActionEncoder
from .adaptive import DiTAdaptive, posemb_flhw
from .dit import (
    Attention,
    DiT,
    DiT_B,
    DiT_L,
    DiT_S,
    DiT_XL,
    DiTBlock,
    TimestepEmbedder,
    Unpatchify,
    get_dit,
    modulate,
)
from .dit_i2v import MilliVidDiTI2V

__all__ = [
    "ActionEncoder",
    "Attention",
    "DiT",
    "DiTAdaptive",
    "DiTBlock",
    "DiT_B",
    "DiT_L",
    "DiT_S",
    "DiT_XL",
    "MilliVidDiTI2V",
    "TimestepEmbedder",
    "Unpatchify",
    "get_dit",
    "modulate",
    "posemb_flhw",
]
