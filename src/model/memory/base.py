"""Architecture-independent parts of a memory model: frame tokenizer, read-out to latents and init.

A memory patch-embeds ``(B, T, C, H, W)`` frames into ``ppf`` tokens per frame, pools them, runs its
recurrence, un-pools the reads and maps them back to latents (plus a DUSt3R-style confidence map). The
subclass provides the constructor, the write side and the forward.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def _sinusoidal_embedding(num_pos: int, dim: int, device, dtype) -> Tensor:
    """Return the standard sinusoidal position table ``(num_pos, dim)``."""
    pos = torch.arange(num_pos, device=device, dtype=torch.float32)[:, None]
    half = dim // 2
    freq = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
    )
    ang = pos * freq[None, :]
    emb = torch.cat([ang.sin(), ang.cos()], dim=-1)
    if emb.shape[-1] < dim:  # odd dim: pad one column
        emb = F.pad(emb, (0, dim - emb.shape[-1]))

    return emb.to(dtype)


class MemoryBase(nn.Module):
    """Tokenizer, read-out and init of a memory model.

    Subclasses set, in their constructor: ``latent_ch``, ``dim``, ``patch_size``, ``patch_grid``,
    ``patch_embedding``, ``head``, ``use_conf_head`` (+ ``conf_head``), ``detok``, ``use_pos_spatial``
    (+ ``pos_spatial``), ``checkpoint_tokenizer`` and ``gradient_checkpointing``; ``use_pos_t`` is optional.

    Attributes:
        _init_skip_prefixes: Module-name prefixes whose Linears keep their own init.
    """

    _init_skip_prefixes: tuple[str, ...] = ()

    def _ckpt_tok(self, fn, *args):
        """Run ``fn(*args)``, checkpointed only under ``checkpoint_tokenizer`` (and while training)."""
        if self.checkpoint_tokenizer and self.gradient_checkpointing and self.training:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _apply(self, fn, recurse: bool = True):
        # Keep every ``_no_weight_decay`` param (decay scalars, norm_affine_fp32 gains) fp32 after
        # ``.to(bf16)``; the layers' own _apply does the same for theirs.
        ret = super()._apply(fn, recurse=recurse)
        with torch.no_grad():
            for p in self.parameters(recurse=True):
                p_is_not_fp32 = p.is_floating_point() and p.dtype != torch.float32
                if getattr(p, "_no_weight_decay", False) and p_is_not_fp32:
                    p.data = p.data.float()

        return ret

    def init_weights(self) -> None:
        """Xavier-init the Linears and the patch embedding, zero the heads, then run the subclass inits."""
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith(self._init_skip_prefixes):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        if self.patch_embedding.bias is not None:
            nn.init.zeros_(self.patch_embedding.bias)

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        if self.use_conf_head:  # raw = 0 gives conf = 2 everywhere at start
            nn.init.zeros_(self.conf_head.weight)
            nn.init.zeros_(self.conf_head.bias)

        self._init_arm_weights()

    def _init_arm_weights(self) -> None:
        """Run the subclass's zero and identity inits; called after the shared ones."""

    def _content(self, latents: Tensor) -> Tensor:
        """Patch-embed frames and add the spatial / temporal codes; return tokens ``(B, S, dim)``.

        ``latents`` is the generic model input ``(B, T, C, H, W)``: VAE latents or raw 0-1 RGB. The
        patch conv and the ``patch_size`` config make the two paths identical in token space.
        """
        B, T = latents.shape[:2]
        f_lat = latents.permute(0, 2, 1, 3, 4)  # b t c h w -> b c t h w
        c = rearrange(self.patch_embedding(f_lat), "b d t h w -> b t (h w) d")  # (B, T, ppf, dim)

        if getattr(self, "use_pos_t", False):  # additive temporal tag on the content stream
            c = c + _sinusoidal_embedding(T, self.dim, latents.device, c.dtype)[None, :, None]

        if self.use_pos_spatial:  # off when the pooler carries position via 2D RoPE (pool_rope)
            c = c + self.pos_spatial[None, None].to(c.dtype)

        return rearrange(c, "b t p d -> b (t p) d")

    def _unpatchify(self, tokens: Tensor, n_q: int) -> Tensor:
        """Fold patch tokens ``(B, n_q*ppf, C*ph*pw)`` back to latents ``(B, n_q, C, H, W)``."""
        ph_t, ph_h, ph_w = self.patch_size
        return rearrange(
            tokens,
            "b (tq hp wp) (c pt ph pw) -> b (tq pt) c (hp ph) (wp pw)",
            tq=n_q,
            hp=self.patch_grid[0],
            wp=self.patch_grid[1],
            c=self.latent_ch,
            pt=ph_t,
            ph=ph_h,
            pw=ph_w,
        )

    def _readout(self, hidden: Tensor, n_q: int) -> tuple[Tensor, Tensor | None]:
        """Map per-token reads ``(B, n_q*pool_K, dim)`` to latents ``(B, n_q, C, H, W)``.

        Returns:
            ``(pred, conf)``; ``conf`` is the DUSt3R-style per-pixel ``1 + exp(raw)``, or None.
        """
        reads = rearrange(hidden, "b (t k) d -> b t k d", t=n_q)
        feat = rearrange(self._ckpt_tok(self.detok, reads), "b t p d -> b (t p) d")  # (B, n_q*ppf, dim)
        pred = self._unpatchify(self.head(feat), n_q=n_q)
        return pred, (self._conf_map(feat, n_q) if self.use_conf_head else None)

    def _conf_map(self, hidden: Tensor, n_q: int) -> Tensor:
        """Return the per-pixel confidence ``(B, n_q, H, W)`` in ``[1, inf)`` (fp32).

        Pixel-aligned with :meth:`_unpatchify`.
        """
        raw = self.conf_head(hidden).float().clamp(max=15.0)  # cap exp against runaway confidence
        return 1.0 + rearrange(
            raw.exp(),
            "b (tq hp wp) (ph pw) -> b tq (hp ph) (wp pw)",
            tq=n_q,
            hp=self.patch_grid[0],
            wp=self.patch_grid[1],
            ph=self.patch_size[1],
            pw=self.patch_size[2],
        )
