"""Token geometry and conditioning assembly for MilliVid's DiT.

Ported from the DiT half of ``src/external/millivid/source/components/adaptivity.py``. Every token
carries an ``(frame, level, height, width)`` index, which becomes an additive sinusoidal position code;
the level also becomes a learned embedding on the per-token conditioning. Position is per token, not
from sequence order, so one forward can hold tokens of different frames and pyramid levels.

Frame indices are made relative before use, so absolute position in a long video never reaches the
network.

Conditioning is upstream's: a three-way action embedding added into ``c`` per token
(:mod:`.action_encoder`), optional here so the bare backbone can run unconditionally. The memory's draft
does not arrive through ``c``: it rides the input channels, projected by the caller's ``patchify``.
"""

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from .action_encoder import ActionEncoder
from .dit import DiT, TimestepEmbedder, get_dit


def posemb_flhw(
    indices: Tensor,
    dim: int,
    temperature: int = 10000,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build an additive sinusoidal position code from per-token (f, l, h, w) indices.

    The level index is excluded: a learned embedding on the conditioning stream carries it, so position
    means the same thing at every level.

    Args:
        indices: Integer indices, ``(..., 4)`` ordered as (frame, level, height, width).
        dim: Width of the code: sin/cos of frame, height and width, the remainder zero-padded.
        temperature: Base of the frequency geometric series.
        dtype: Dtype of the returned code.

    Returns:
        The position code, ``(..., dim)``.
    """
    omega = torch.arange(dim // 6, device=indices.device) / (dim // 6 - 1)
    omega = 1.0 / (temperature**omega)
    index_f, _, index_h, index_w = indices.unbind(dim=-1)
    f = index_f[..., None] * omega
    h = index_h[..., None] * omega
    w = index_w[..., None] * omega
    pe = torch.cat((f.sin(), f.cos(), h.sin(), h.cos(), w.sin(), w.cos()), dim=-1)
    pe = torch.cat((pe, torch.zeros_like(pe[..., : dim - pe.shape[-1]])), dim=-1)
    return pe.type(dtype)


class DiTAdaptive(nn.Module):
    """MilliVid's DiT backbone plus its position code, level embedding and timestep embedding.

    Args:
        num_levels: Number of pyramid levels the level embedding must cover.
        model_size: One of ``"S"``, ``"B"``, ``"L"``, ``"XL"``.

    Attributes:
        dit: The block stack.
        time_embedding: Per-token timestep embedding.
        level_embedding: Learned per-level embedding.
        action_encoder: Per-token action embedding.
    """

    time_embedding: TimestepEmbedder
    level_embedding: nn.Embedding
    action_encoder: ActionEncoder
    dit: DiT

    def __init__(self, num_levels: int, model_size: Literal["S", "B", "L", "XL"]) -> None:
        super().__init__()
        self.dit = get_dit(model_size)
        self.time_embedding = TimestepEmbedder(self.dit.hidden_channels)
        self.level_embedding = nn.Embedding(num_levels, self.dit.hidden_channels)
        self.action_encoder = ActionEncoder(self.dit.hidden_channels)

    @staticmethod
    def make_indices_relative(indices: Tensor) -> Tensor:
        """Rebase frame indices so the earliest token in each batch element sits at frame 0.

        Args:
            indices: Per-token indices, ``(batch, token, 4)``.

        Returns:
            The same indices with the frame component shifted per batch element.
        """
        index_f, index_l, index_h, index_w = indices.unbind(dim=-1)
        offset = index_f.min(dim=-1).values[:, None]
        return torch.stack((index_f - offset, index_l, index_h, index_w), dim=-1)

    def forward(
        self,
        x: Tensor,
        indices: Tensor,
        t: Tensor,
        actions: Tensor | None = None,
        action_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run the backbone over geometry-indexed tokens.

        Args:
            x: Tokens already projected to the backbone width, ``(batch, token, channel)``.
            indices: Per-token (frame, level, height, width) indices, ``(batch, token, 4)``.
            t: Per-token noise level in ``[0, 1]``, ``(batch, token)``.
            actions: Per-token action carrier, ``(batch, token, action_channel)``, column 0 read;
                ``None`` runs without action conditioning.
            action_mask: Per-sample keep flag, ``(batch,)``; False zeroes that sample's action embedding
                (upstream's null branch for classifier-free guidance). ``None`` keeps every sample.

        Returns:
            The output tokens and the per-token conditioning, which the read-out layer needs.
        """
        indices = self.make_indices_relative(indices)

        x = x + posemb_flhw(indices, self.dit.hidden_channels)
        _, index_l, _, _ = indices.unbind(dim=-1)
        c = self.time_embedding(t) + self.level_embedding(index_l)
        if actions is not None:
            embedded = self.action_encoder(actions)
            if action_mask is not None:
                embedded = torch.where(action_mask[:, None, None], embedded, 0)
            c = c + embedded

        return self.dit(x, c), c

    @property
    def hidden_channels(self) -> int:
        """Backbone token width."""
        return self.dit.hidden_channels
