"""First-frame-conditioned I2V diffusion on MilliVid's DiT backbone.

The MilliVid counterpart of :class:`~src.model.dit.dit_bidir.DiTBidir`. The clip is
``[ context | generation ]``: the leading frames are clean at ``t = 0``, the trailing ``num_gen`` frames
are noised at one shared level, attention is all-to-all, and the model predicts the generation frames.

The split comes from the call (``num_gen = noisy_gen.shape[1]``), so one module serves three uses:

  * Bidirectional pretraining (``num_gen = T - 1``): one clean anchor frame, everything else generated.
  * The Minecraft DiT (``num_gen = 3``, ``coarse`` supplied): a 6-frame clean window plus a 3-frame
    chunk conditioned on the memory's draft (9 frames = 2,304 tokens).
  * The memoryless baseline (``num_gen = 3``, ``coarse=None``): the same geometry with no memory.

Input channels follow ``dit_memory``: ``[ latent(32) | mask(1) | cond(32) ]``. A context frame carries its
own clean latent and mask 1; a generation frame carries the draft and its per-cell trust, or zeros in both
when there is no draft. Differences from ``DiTBidir``: no SINK stream (a clean anchor is tokens carrying
``t = 0``), no attention mask (dense all-to-all), and one mask channel (the autoencoder is per frame).
Actions use upstream's three-way embedding (forward, turn left, turn right) on the modulation stream.
"""

from __future__ import annotations

from pathlib import Path

import torch
from einops import rearrange, repeat
from omegaconf import DictConfig
from torch import Tensor, nn

from .adaptive import DiTAdaptive
from .dit import Unpatchify


class MilliVidDiTI2V(nn.Module):
    """Bidirectional I2V DiT over ``[ context | generation ]`` on MilliVid's backbone.

    The leading ``T - num_gen`` frames are clean context (``t = 0``); the trailing ``num_gen`` frames share
    one noise level and attend to everything. A pure network: the caller noises the input, supplies the
    draft and owns the loss, so no schedule or parameterization is baked in.

    Args:
        cfg: The full Hydra config. Reads ``image_shape``, ``patch_shape`` and ``latent_channels`` of
            ``cfg.model`` for the latent geometry, ``model_size`` and ``available_num_levels`` for the
            backbone.

    Attributes:
        dit: The geometry-indexed MilliVid backbone.
        patchify: Projection from ``[latent | mask | cond]`` channels into the backbone width.
        unpatchify: Zero-initialized read-out back to latent channels.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model

        # One token per latent cell: MilliVid patchifies with a Linear over channels, so image_shape /
        # patch_shape only derive the grid.
        self.latent_channels = int(mcfg.get("latent_channels", 32))
        self.image_shape = tuple(int(v) for v in mcfg.get("image_shape", (256, 256)))
        self.patch_shape = tuple(int(v) for v in mcfg.get("patch_shape", (16, 16)))
        image_h, image_w = self.image_shape
        patch_h, patch_w = self.patch_shape
        assert image_h % patch_h == 0 and image_w % patch_w == 0, (
            f"image {self.image_shape} must divide patch {self.patch_shape}"
        )
        self.latent_h = image_h // patch_h
        self.latent_w = image_w // patch_w
        self.ppf = self.latent_h * self.latent_w

        # [ latent | mask | cond ], as dit_memory; one mask channel (no temporal fold).
        self.mask_ch = int(mcfg.get("mask_ch", 1))
        self.cond_ch = self.mask_ch + self.latent_channels
        self.in_ch = self.latent_channels + self.cond_ch

        # available_num_levels sizes the level embedding only: every token is emitted at level 0.
        self.model_size = str(mcfg.get("model_size", "B"))
        self.available_num_levels = int(mcfg.get("available_num_levels", 4))

        # Upstream's coupled guidance dropout (drops the actions and the context together); off by default,
        # the paper evaluates without CFG.
        self.guidance_dropout_probability = float(mcfg.get("guidance_dropout_probability", 0.0))

        self.dit = DiTAdaptive(self.available_num_levels, self.model_size)
        self.patchify = nn.Linear(self.in_ch, self.dit.hidden_channels)
        self.unpatchify = Unpatchify(self.dit.hidden_channels, self.latent_channels)

        self.gradient_checkpointing = False

    @property
    def hidden_channels(self) -> int:
        """Backbone token width."""
        return self.dit.hidden_channels

    @property
    def latent_shape(self) -> tuple[int, int]:
        """Latent grid at level 0, as ``(height, width)``."""
        return self.latent_h, self.latent_w

    @torch.no_grad()
    def load_millivid_checkpoint(self, path: str | Path, prefix: str = "dit.") -> dict[str, list[str]]:
        """Warm-start from a released MilliVid checkpoint.

        ``full_resolution_rollout_192k`` and ``millivid_192k`` load; ``framepack_192k`` does not (four
        separate patchify layers). ``patchify.weight`` is widened with zeroed mask / cond columns, so at
        init the model reproduces the pretrained network. The donor's action embedding is reused as is,
        which assumes LoopCraft's action convention (three actions, 10-degree turns).

        Note:
            The released weights use a variance-preserving v-prediction objective
            (``v = alpha_t * eps - sigma_t * x``), not rectified flow.

        Args:
            path: Path to the ``.ckpt``: a raw state dict or the released ``{"model": ...}`` wrapper.
            prefix: Key prefix to strip (the released checkpoints nest the DiT under ``dit.``).

        Returns:
            A report with keys ``loaded``, ``adapted``, ``skipped`` (in the donor, not here) and
            ``missing`` (here, not in the donor).

        Raises:
            ValueError: If no key in the checkpoint carries ``prefix``.
        """
        raw = torch.load(Path(path), map_location="cpu", mmap=True)
        state = raw.get("model", raw) if isinstance(raw, dict) else raw
        donor = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        if not donor:
            raise ValueError(f"no keys under prefix {prefix!r} in {path}; found e.g. {sorted(state)[:3]}")

        own = self.state_dict()
        to_load: dict[str, Tensor] = {}
        loaded, adapted, skipped = [], [], []
        for key, value in donor.items():
            if key not in own:
                skipped.append(key)
            elif value.shape == own[key].shape:
                to_load[key] = value
                loaded.append(key)
            elif key == "patchify.weight" and value.shape[1] == self.latent_channels:
                widened = torch.zeros_like(own[key])
                widened[:, : self.latent_channels] = value
                to_load[key] = widened
                adapted.append(key)
            else:
                skipped.append(key)

        self.load_state_dict(to_load, strict=False)
        return {
            "loaded": sorted(loaded),
            "adapted": sorted(adapted),
            "skipped": sorted(skipped),
            "missing": sorted(set(own) - set(to_load)),
        }

    def build_cond(
        self,
        latents: Tensor,
        num_gen: int,
        coarse: Tensor | None = None,
        trust: Tensor | float | None = None,
    ) -> Tensor:
        """Build the conditioning block ``(B, T, cond_ch, H, W)`` = ``[ mask | cond ]``.

          * context frames ``[0, T - num_gen)``: ``cond`` is the frame's own clean latent, ``mask`` is 1.
          * generation frames: ``cond`` is the memory's draft, ``mask`` its per-cell trust; both zero
            when there is no draft.

        Args:
            latents: ``(B, T, C, H, W)`` clean latents. Only the context frames are read; a generation
                frame's own latent is the target.
            num_gen: Number of generation frames, at the end of the clip.
            coarse: ``(B, num_gen, C, H, W)`` draft of the generation frames, or None.
            trust: Per-cell trust in ``coarse``, ``(B, num_gen, H, W)`` or a scalar; None means 1 wherever
                a draft exists. Under ``conf_cond`` this is ``1 - tau_c``.

        Returns:
            The conditioning block, ``(B, T, cond_ch, H, W)``.

        Raises:
            AssertionError: If ``trust`` is given without ``coarse``, or ``coarse`` does not cover
                exactly the generation frames.
        """
        batch, num_frames = latents.shape[:2]
        height, width = latents.shape[-2:]
        num_ctx = num_frames - num_gen
        assert coarse is not None or trust is None, "trust without a draft to trust is meaningless"

        mask = latents.new_zeros(batch, num_frames, self.mask_ch, height, width)
        cond = torch.zeros_like(latents)

        mask[:, :num_ctx] = 1.0
        cond[:, :num_ctx] = latents[:, :num_ctx]

        if coarse is not None:
            assert coarse.shape[1] == num_gen, (
                f"coarse must cover the {num_gen} generation frames; got {coarse.shape[1]}"
            )
            cond[:, num_ctx:] = coarse.to(cond.dtype)
            if trust is None:
                mask[:, num_ctx:] = 1.0
            elif torch.is_tensor(trust):
                assert trust.shape[:2] == (batch, num_gen), (
                    f"trust must be (B, num_gen, H, W); got {tuple(trust.shape)}"
                )
                mask[:, num_ctx:] = trust.to(mask.dtype)[:, :, None]
            else:
                mask[:, num_ctx:] = float(trust)

        return torch.cat([mask, cond], dim=2)

    def build_indices(self, batch: int, num_frames: int, device: torch.device) -> Tensor:
        """Build per-token ``(frame, level, height, width)`` indices in ``(f h w)`` token order.

        Args:
            batch: Batch size.
            num_frames: Frames in the clip.
            device: Device for the returned tensor.

        Returns:
            Indices, ``(batch, num_frames * ppf, 4)``, int32, all at level 0.
        """
        f = torch.arange(num_frames, device=device, dtype=torch.int32)
        h = torch.arange(self.latent_h, device=device, dtype=torch.int32)
        w = torch.arange(self.latent_w, device=device, dtype=torch.int32)
        index_f, index_h, index_w = torch.meshgrid(f, h, w, indexing="ij")
        index_l = torch.zeros_like(index_f)
        indices = torch.stack((index_f, index_l, index_h, index_w), dim=-1)
        return rearrange(indices, "f h w flhw -> (f h w) flhw")[None].expand(batch, -1, -1)

    def forward(
        self,
        latents: Tensor,
        noisy_gen: Tensor,
        t_gen: Tensor,
        actions: Tensor,
        coarse: Tensor | None = None,
        trust: Tensor | float | None = None,
        t_ctx: Tensor | None = None,
    ) -> Tensor:
        """Run one bidirectional forward over ``[ context | generation ]``.

        ``num_gen = noisy_gen.shape[1]``; the leading ``T - num_gen`` frames are clean context. ``actions``
        is required, so a forgotten argument raises instead of training an action-blind model.

        Args:
            latents: ``(B, T, C, H, W)`` clean latents; only the context frames are read.
            noisy_gen: ``(B, num_gen, C, H, W)`` noised generation frames, the tail of the clip.
            t_gen: ``(B, 1)`` noise level shared by every generation frame.
            actions: ``(B, T, action_channel)`` upstream's carrier, column 0 holding the action index.
                ``actions[:, f]`` is the action that produced frame ``f`` from frame ``f - 1``; frame 0's
                entry is filler (0 in LoopCraft).
            coarse: ``(B, num_gen, C, H, W)`` draft of the generation frames, or None.
            trust: Per-cell trust in ``coarse``, ``(B, num_gen, H, W)`` or a scalar; None means 1.
            t_ctx: ``(B, num_ctx)`` per-frame noise level the caller already applied to the context
                frames of ``latents``; None means clean context.

        Returns:
            ``(B, num_gen, C, H, W)`` prediction on the generation frames, in the caller's
            parameterization.
        """
        batch, num_frames = latents.shape[:2]
        device = latents.device
        num_gen = noisy_gen.shape[1]
        num_ctx = num_frames - num_gen
        assert num_ctx >= 1, (
            f"the clip needs at least one clean context frame: T={num_frames}, num_gen={num_gen}"
        )
        assert t_gen.shape[1] == 1, (
            f"bidirectional training uses ONE noise level per clip; got t_gen {tuple(t_gen.shape)}"
        )
        assert actions.shape[:2] == (batch, num_frames), (
            f"actions must cover every frame: expected {(batch, num_frames)}, got {tuple(actions.shape[:2])}"
        )
        # An unremapped action vocabulary (e.g. a dataset with four classes) would index out of bounds
        # inside a CUDA kernel; catch it here.
        num_actions = self.dit.action_encoder.action_embedding.num_embeddings
        index = actions[:, :, 0]
        assert int(index.min()) >= 0 and int(index.max()) < num_actions, (
            f"action index out of range for an {num_actions}-action embedding: "
            f"saw [{int(index.min())}, {int(index.max())}]. Remap the dataset's vocabulary."
        )

        x = torch.cat([latents[:, :num_ctx], noisy_gen], dim=1)
        x = torch.cat([x, self.build_cond(latents, num_gen, coarse, trust)], dim=2)
        x = rearrange(x, "b t c h w -> b (t h w) c")

        # Upstream's coupled guidance dropout: one flip per sample drops the actions and marks the whole
        # context t = 1 (no context).
        keep = torch.ones(batch, dtype=torch.bool, device=device)
        if self.training and self.guidance_dropout_probability > 0.0:
            keep = torch.rand(batch, device=device) > self.guidance_dropout_probability

        # Per-token noise level: 0 marks the context clean, as upstream marks CONTEXT.
        t_tok = t_gen[:, 0:1].expand(batch, num_frames * self.ppf).clone()
        t_tok[:, : num_ctx * self.ppf] = (~keep).to(t_tok.dtype)[:, None]
        if t_ctx is not None:
            # A dropped row keeps its t = 1: "no context" outranks any per-frame level.
            assert t_ctx.shape == (batch, num_ctx), (
                f"t_ctx must label every context frame: expected {(batch, num_ctx)}, got {tuple(t_ctx.shape)}"
            )
            ctx_tok = repeat(t_ctx.to(t_tok.dtype), "b f -> b (f p)", p=self.ppf)
            t_tok[:, : num_ctx * self.ppf] = torch.where(
                keep[:, None], ctx_tok, t_tok[:, : num_ctx * self.ppf]
            )

        # Every token of frame f carries frame f's action, in the (f h w) order of build_indices.
        actions_tok = repeat(actions, "b f c -> b (f h w) c", h=self.latent_h, w=self.latent_w)

        indices = self.build_indices(batch, num_frames, device)
        h, c = self.dit(self.patchify(x), indices, t_tok, actions_tok, action_mask=keep)
        out = self.unpatchify(h, c)

        out = rearrange(out, "b (t h w) c -> b t c h w", t=num_frames, h=self.latent_h, w=self.latent_w)
        return out[:, num_ctx:]
