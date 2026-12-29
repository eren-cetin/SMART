"""MilliVid's action conditioning.

Ported from ``src/external/millivid/source/components/action_encoder.py``: a three-row lookup table
(``{0: forward, 1: turn left, 2: turn right}``) whose embedding :class:`~.adaptive.DiTAdaptive` adds
into the per-token modulation stream.

Two upstream details are kept so the released ``nn.Embedding(3, 768)`` transfers:

  * the carrier is a float tensor of which only column 0 is read. Upstream stores ``(T, 6)`` per frame
    (action index, then x / y / z / yaw / pitch), so a MilliVid-format dataset drops in unchanged.
  * exactly three rows. A fourth "no action" class for frame 0 would break the warm start; LoopCraft
    fills frame 0 with class 0.

Upstream's ``extend_actions`` (the demo's random-walk action generator) is not ported.
"""

import torch.nn as nn
from torch import Tensor

# The action carrier is (frame, 6) float32 of which only column 0, the action index, is read. The width
# keeps MilliVid-format datasets drop-in.
ACTION_CHANNELS = 6


class ActionEncoder(nn.Module):
    """Embed a discrete action index into the backbone width.

    Args:
        hidden_channels: Backbone token width.
        num_actions: Size of the action vocabulary. Three for LoopCraft, and changing it breaks
            checkpoint compatibility with the released models.

    Attributes:
        action_embedding: The lookup table, ``(num_actions, hidden_channels)``.
    """

    action_embedding: nn.Embedding

    def __init__(self, hidden_channels: int, num_actions: int = 3) -> None:
        super().__init__()
        self.action_embedding = nn.Embedding(num_actions, hidden_channels)

    def forward(self, actions: Tensor) -> Tensor:
        """Look up one embedding per token.

        Args:
            actions: ``(batch, sequence, action_channel)``. Only column 0 is read, and it must hold
                an integer action index.

        Returns:
            The embeddings, ``(batch, sequence, hidden_channels)``.
        """
        return self.action_embedding(actions[:, :, 0].int())

    @classmethod
    def num_action_channels(cls) -> int:
        """Width of the action carrier upstream writes into its latent files."""
        return 6
