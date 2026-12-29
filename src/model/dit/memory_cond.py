"""Memory-draft conditioning shared by the DiTs that hold a frozen memory (``self.ssm``).

``DraftConditioned`` holds the train-time draft corruption that makes the trust label matter.
``DraftChannels`` adds the Wan2.1-I2V channel layout ``[ latent | mask | cond ]``, where ``cond`` carries
the draft and ``mask`` its per-cell trust ``1 - tau_c``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def conf_to_tau(conf: Tensor, alpha: float, tau_max: float, floor: float = 0.0) -> Tensor:
    """Map memory confidence (``>= 1``) to a distrust label ``tau_c`` in ``[0, tau_max]``.

    Inverts the confidence-loss equilibrium ``conf = alpha / (err + floor)`` and normalizes by the largest
    expressible error: ``tau_c = clip(max(alpha / conf - floor, 0) / (alpha - floor), 0, tau_max)``.

    Args:
        conf: Memory confidence, ``>= 1``.
        alpha: The memory's confidence-loss constant
            (:func:`src.model.memory.frozen.resolve_conf_calibration`).
        tau_max: Upper bound, below the ``tau = 1`` label of a corrupted or dropped draft.
        floor: The memory's confidence-loss floor.

    Returns:
        ``tau_c`` in fp32, the shape of ``conf``.

    Note:
        Train and rollout must use the same mapping.
    """
    err_hat = (alpha / conf.float() - floor).clamp_min(0.0)
    return (err_hat / max(alpha - floor, 1e-6)).clamp(0.0, tau_max)


class DraftConditioned:
    """Draft handling for a memory-holding DiT; expects ``conf_p_*`` and ``ssm`` on the model."""

    def train(self, mode: bool = True):
        """Switch the DiT's mode; a frozen memory stays in eval mode.

        ``nn.Module.train`` reaches every child, the memory included, which would switch the memory's
        train-only noise on (Gumbel routing noise, pool-token dropout) while the DiT trains on its drafts.
        A memory with a trainable parameter (``train.freeze_memory: false``) follows the DiT's mode.
        """
        super().train(mode)
        if not any(p.requires_grad for p in self.ssm.parameters()):
            self.ssm.eval()

        return self

    def _augment_coarse(self, coarse: Tensor, tau_gen: Tensor) -> tuple[Tensor, Tensor]:
        """Corrupt the draft at train time so the tau label must be consulted (SplatDiff / See3D style).

        ``p_stream``: the whole draft becomes noise at ``tau = 1`` (prior-only mode, the CFG null branch).
        ``p_frame``: frames are blended toward noise (exact label) or swapped for another frame's draft at
        ``tau = 1``. ``p_cell``: cells blended toward noise, label raised to match. No-ops at rate 0; frame 0
        of ``coarse`` (the ground-truth copy) is never touched.
        """
        coarse = coarse.clone()
        tau_gen = tau_gen.clone()

        if self.conf_p_stream > 0:
            drop = torch.rand(coarse.shape[0], device=coarse.device) < self.conf_p_stream
            if drop.any():
                coarse[drop, 1:] = torch.randn_like(coarse[drop, 1:])
                tau_gen[drop] = 1.0

        # One generated frame has no other frame to swap with; skipped as training.noising.augment_draft does.
        if self.conf_p_frame > 0 and tau_gen.shape[1] > 1:
            B, Tg = tau_gen.shape[:2]
            device = tau_gen.device
            sel = torch.rand(B, Tg, device=device) < self.conf_p_frame  # (B, Tg)
            shuf = sel & (torch.rand(B, Tg, device=device) < self.conf_frame_shuffle)
            blend = sel & ~shuf
            g = coarse[:, 1:]
            if shuf.any():
                # Donor = a random other frame's draft (offset in [1, Tg) guarantees src != self).
                src = (
                    torch.arange(Tg, device=device)[None] + torch.randint(1, Tg, (B, Tg), device=device)
                ) % Tg
                donor = torch.gather(g, 1, src[:, :, None, None, None].expand_as(g))
                g = torch.where(shuf[:, :, None, None, None].expand_as(g), donor, g)
                tau_gen = torch.where(shuf[:, :, None, None], torch.ones_like(tau_gen), tau_gen)
            if blend.any():
                t_a = torch.rand(B, Tg, device=device)
                mixed = (1.0 - t_a[:, :, None, None, None]) * g + t_a[
                    :, :, None, None, None
                ] * torch.randn_like(g)
                g = torch.where(blend[:, :, None, None, None].expand_as(g), mixed, g)
                tau_gen = torch.where(
                    blend[:, :, None, None], torch.maximum(tau_gen, t_a[:, :, None, None]), tau_gen
                )
            coarse[:, 1:] = g

        if self.conf_p_cell > 0:
            sel = torch.rand_like(tau_gen) < self.conf_p_cell  # (B, T_gen, H, W)
            t_a = torch.rand_like(tau_gen)
            mixed = (1.0 - t_a[:, :, None]) * coarse[:, 1:] + t_a[:, :, None] * torch.randn_like(
                coarse[:, 1:]
            )
            coarse[:, 1:] = torch.where(sel[:, :, None].expand_as(mixed), mixed, coarse[:, 1:])
            tau_gen = torch.where(sel, torch.maximum(tau_gen, t_a), tau_gen)

        return coarse, tau_gen


class DraftChannels(DraftConditioned):
    """The draft as Wan2.1-I2V input channels; expects ``mask_ch``, ``conf_*`` and ``ctx_cond_draft``."""

    def _with_cond(self, lat: Tensor, cond: Tensor, trust: Tensor | float) -> Tensor:
        """Assemble one stream's ``[ latent | mask | cond ]`` block ``(B, n, in_ch, H, W)``.

        Args:
            lat: ``(B, n, latent_ch, H, W)`` this stream's latent channels (clean or noised).
            cond: ``(B, n, latent_ch, H, W)`` conditioning content: the draft on the GENERATION stream, the
                frame's own latent on SINK / CONTEXT (Lyra's ``cond_hist``).
            trust: Per-cell trust in ``[0, 1]`` as ``(B, n, H, W)``, or a scalar; broadcast over the
                ``mask_ch`` mask channels.
        """
        if not torch.is_tensor(trust):
            trust = lat.new_full((lat.shape[0], lat.shape[1], *lat.shape[-2:]), float(trust))

        mask = trust.to(lat.dtype)[:, :, None].expand(-1, -1, self.mask_ch, -1, -1)
        return torch.cat([lat, mask, cond.to(lat.dtype)], dim=2)

    def _trust_from_conf(self, conf: Tensor | None) -> Tensor | float:
        """Return the per-cell trust ``1 - tau_c``; 1.0 without ``conf_cond``, a label or a confidence.

        ``self.trust_override`` (an evaluation-only override, set by the eval task) replaces the map with that
        constant: 0.0 = "the draft is worthless" (the trained null label), 1.0 = "the draft is exact".
        """
        if not self.conf_cond or conf is None or self.conf_label == "none":
            return 1.0

        override = getattr(self, "trust_override", None)
        if override is not None:
            return float(override)

        return (1.0 - self.conf_to_tau(conf)).clamp(0.0, 1.0)

    def _ctx_block(
        self, ctx_lat: Tensor, coarse_ctx: Tensor | None = None, trust: Tensor | float = 1.0
    ) -> Tensor:
        """Assemble the CONTEXT stream's ``[ latent | mask | cond ]`` block.

        ``ctx_cond_draft`` off (or no draft): ``cond`` is the frame's own latent at trust 1. On: ``cond`` is
        the draft for that frame and ``trust`` describes it. The caller owns ``trust`` because in training the
        label must describe the draft after :meth:`_augment_coarse` corrupted it.
        """
        if not self.ctx_cond_draft or coarse_ctx is None:
            return self._with_cond(ctx_lat, ctx_lat, 1.0)

        return self._with_cond(ctx_lat, coarse_ctx.to(ctx_lat.dtype), trust)

    def conf_to_tau(self, conf: Tensor) -> Tensor:
        """Return the distrust label ``tau_c`` for the mask channels; see :func:`conf_to_tau`."""
        return conf_to_tau(conf, self.conf_alpha, self.conf_tau_max, self.conf_floor)
