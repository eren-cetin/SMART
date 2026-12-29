"""SceneTok/FlexTok-style patch pooling for the slot memory.

Each frame's ``ppf`` patch tokens are pooled into ``pool_K`` dense tokens written to memory (``FramePooler``,
learned-query cross-attention, or ``FlexTokFramePooler``, joint masked self-attention), and the per-frame
read is un-pooled back to ``ppf`` patches (``FrameDetokenizer``). ``nested_prefix_mask`` is the FlexTok
nested-prefix dropout. Geometry stays outside these modules: the pooled tokens get their addresses from the
model.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from einops import einsum, rearrange, repeat
from fla.modules import GatedMLP, RMSNorm
from torch import Tensor, nn
from wan.modules.attention import flash_attention
from wan.modules.model import WanT2VCrossAttention

from src.model.embeddings.rope import RoPE2D, _rope_1d

__all__ = ["FramePooler", "RayPooler", "FlexTokFramePooler", "get_pooler", "tile_patch_perm"]


def tile_patch_perm(grid_hw: tuple[int, int], tiles: tuple[int, int]) -> Tensor:
    """Return the row-major patch indices of a ``(gh, gw)`` grid reordered tile by tile.

    Tile ``k = r * cols + c`` covers grid rows ``[r*th, (r+1)*th)`` and cols ``[c*tw, (c+1)*tw)``;
    the returned ``(gh*gw,)`` long tensor lists tile 0's patches first, then tile 1's, and so on.
    """
    gh, gw = grid_hw
    rows, cols = tiles
    assert gh % rows == 0 and gw % cols == 0, f"grid {grid_hw} is not divisible by tiles {tiles}"
    # [r, i, c, j] = (r*th+i)*gw + c*tw+j
    idx = torch.arange(gh * gw).view(rows, gh // rows, cols, gw // cols)
    return rearrange(idx, "r i c j -> (r c) (i j)").reshape(-1)


class _RoPEKeyCrossAttn(WanT2VCrossAttention):
    """``WanT2VCrossAttention`` that rotates the context keys by a 2D spatial RoPE (queries and values stay)."""

    def forward(self, x: Tensor, context: Tensor, rope2d: RoPE2D) -> Tensor:
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        k = rope2d(k)
        x = flash_attention(q, k, v)
        return self.o(x.flatten(2))


class _CausalSelfAttn(WanT2VCrossAttention):
    """Causal self-attention over the query tokens, so a kept prefix ``[0:k]`` is self-contained.

    Same signature as ``WanT2VCrossAttention`` (``context`` ignored) so it drops into ``_CrossBlock``.
    """

    def forward(self, x: Tensor, context: Tensor | None = None, context_lens: Tensor | None = None) -> Tensor:
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(x)).view(b, -1, n, d)
        v = self.v(x).view(b, -1, n, d)
        x = flash_attention(q, k, v, causal=True)
        return self.o(x.flatten(2))


class _CrossBlock(nn.Module):
    """Pre-norm ``[self-attn?, cross-attn, gated-MLP]`` over query tokens reading a context.

    The self-attention runs as a cross-attention with ``context == query`` to stay RoPE-free (the pooled
    tokens have no order). ``causal_sa`` makes it causal; ``sa_post`` moves it after the cross-attention,
    since at depth 1 a self-attention over the constant learned queries mixes nothing.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        self_attn: bool,
        ffn_mult: int = 4,
        norm_eps: float = 1e-6,
        rope_kv: bool = False,
        causal_sa: bool = False,
        sa_post: bool = False,
    ):
        super().__init__()
        self.use_self_attn = bool(self_attn)
        self.sa_post = bool(sa_post)
        self.rope_kv = bool(rope_kv)  # rotate the cross-attn keys (gridded patches) by 2D RoPE
        if self.use_self_attn:
            self.sa_norm = RMSNorm(dim, eps=norm_eps)
            sa_cls = _CausalSelfAttn if causal_sa else WanT2VCrossAttention
            self.sa = sa_cls(dim, num_heads, qk_norm=True, eps=norm_eps)

        self.q_norm = RMSNorm(dim, eps=norm_eps)
        ca_cls = _RoPEKeyCrossAttn if self.rope_kv else WanT2VCrossAttention
        self.ca = ca_cls(dim, num_heads, qk_norm=True, eps=norm_eps)
        self.mlp_norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = GatedMLP(hidden_size=dim, intermediate_size=ffn_mult * dim, hidden_act="swish")

    def forward(self, q: Tensor, kv: Tensor, rope2d=None, n_tiles: int | None = None) -> Tensor:
        """Let ``q (b, K, d)`` read ``kv (b, P, d)``; ``rope2d`` is the key rotation (module or callable).

        With ``n_tiles`` the ``kv`` arrive tile-major and query ``k`` attends only the patches of tile ``k``;
        the self-attention and MLP still run over the whole frame.
        """
        if self.use_self_attn and not self.sa_post:
            qn = self.sa_norm(q)
            q = q + self.sa(qn, qn, None)

        if n_tiles is not None:
            qt = rearrange(self.q_norm(q), "b k d -> (b k) 1 d")
            kt = rearrange(kv, "b (k p) d -> (b k) p d", k=n_tiles)
            ca = self.ca(qt, kt, rope2d) if self.rope_kv else self.ca(qt, kt, None)
            q = q + rearrange(ca, "(b k) 1 d -> b k d", k=n_tiles)
        elif self.rope_kv:
            q = q + self.ca(self.q_norm(q), kv, rope2d)
        else:
            q = q + self.ca(self.q_norm(q), kv, None)

        if self.use_self_attn and self.sa_post:
            qn = self.sa_norm(q)
            q = q + self.sa(qn, qn, None)

        q = q + self.mlp(self.mlp_norm(q))
        return q


class FramePooler(nn.Module):
    """Pool each frame's ``ppf`` patch tokens into ``pool_K`` dense tokens with learned queries (SceneTok).

    Args:
        dim: Model width.
        num_heads: Attention heads.
        ppf: Patches per frame.
        pool_K: Pooled tokens per frame.
        depth: Cross-attention blocks.
        norm_eps: RMSNorm epsilon.
        rope_hw: ``(H, W)`` patch grid; when set the patch keys carry a 2D spatial RoPE, otherwise the
            caller supplies an additive patch position code.
        causal_sa: Causal pooled-token self-attention, so a prefix ``[0:k]`` is a self-contained code.
        sa_post: Self-attention after the cross-attention in each block.
        tiles: ``(rows, cols)`` with ``rows * cols == pool_K``: query ``k`` attends only the patches of image
            tile ``k`` (:func:`tile_patch_perm`), so token ``k`` is a fixed region. Needs ``rope_hw``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ppf: int,
        pool_K: int,
        depth: int = 2,
        norm_eps: float = 1e-5,
        rope_hw: tuple[int, int] | None = None,
        causal_sa: bool = False,
        sa_post: bool = False,
        tiles: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.pool_K = int(pool_K)
        self.rope_hw = tuple(rope_hw) if rope_hw is not None else None
        self.tiles = tuple(int(t) for t in tiles) if tiles is not None else None
        if self.tiles is not None:
            assert self.rope_hw is not None, "tiles need rope_hw (the patch grid)"
            assert self.tiles[0] * self.tiles[1] == self.pool_K, (
                f"tiles {self.tiles} must multiply to pool_K {pool_K}"
            )
            self.register_buffer("tile_perm", tile_patch_perm(self.rope_hw, self.tiles), persistent=False)
        self.queries = nn.Parameter(torch.zeros(self.pool_K, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _CrossBlock(
                    dim,
                    num_heads,
                    self_attn=True,
                    norm_eps=norm_eps,
                    rope_kv=self.rope_hw is not None,
                    causal_sa=causal_sa,
                    sa_post=sa_post,
                )
                for _ in range(depth)
            ]
        )

        self.out_norm = RMSNorm(dim, eps=norm_eps)
        self.rope2d = RoPE2D(dim // num_heads, self.rope_hw) if self.rope_hw is not None else None

    def _tiled_rope(self, bt: int, device):
        """Return the key rotation for the tile-major layout: the grid RoPE tables in tile order."""
        if self.rope2d is None:
            return None

        p = self.rope_hw[0] * self.rope_hw[1] // self.pool_K  # patches per tile
        cos = self.rope2d.rope_cos.to(device)[self.tile_perm].view(1, self.pool_K, p, 1, -1)
        sin = self.rope2d.rope_sin.to(device)[self.tile_perm].view(1, self.pool_K, p, 1, -1)
        cos = cos.expand(bt, -1, -1, -1, -1).reshape(bt * self.pool_K, p, 1, -1)
        sin = sin.expand(bt, -1, -1, -1, -1).reshape(bt * self.pool_K, p, 1, -1)
        return lambda k: _rope_1d(k, cos, sin)  # k: (bt * K, p, heads, head_dim)

    def forward(self, patches: Tensor) -> Tensor:
        """Pool ``(B, T, ppf, dim)`` patches to ``(B, T, pool_K, dim)``."""
        B, T = patches.shape[:2]
        kv = rearrange(patches, "b t p d -> (b t) p d")
        q = repeat(self.queries, "k d -> bt k d", bt=B * T)

        if self.tiles is not None:  # tile-major patches; query k reads tile k only
            kv = kv[:, self.tile_perm]
            rope = self._tiled_rope(kv.shape[0], kv.device)
            for blk in self.blocks:
                q = blk(q, kv, rope, n_tiles=self.pool_K)
        else:
            for blk in self.blocks:
                q = blk(q, kv, self.rope2d)

        q = self.out_norm(q)
        return rearrange(q, "(b t) k d -> b t k d", b=B, t=T)


class RayPooler(nn.Module):
    """Pool each frame's ``ppf`` patch Plucker rays into ``pool_K`` per-region ray addresses.

    Learned queries score the patch rays (single-head attention on a linear key of the raw Plucker); a
    region's address is the attention-weighted convex combination of its rays, pose-only by construction.

    Args:
        pool_K: Region queries (the pooled write tokens per frame).
        width: Attention width.
    """

    def __init__(self, pool_K: int, width: int = 64):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(pool_K, width))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.key = nn.Linear(6, width, bias=False)
        self.scale = width**-0.5

    def forward(self, plucker: Tensor) -> Tensor:
        """Pool ``(B, T, ppf, 6)`` rays to ``(B, T, pool_K, 6)`` attention-weighted ray bundles."""
        logits = einsum(self.queries, self.key(plucker), "k w, b t p w -> b t k p") * self.scale
        return einsum(logits.softmax(dim=-1), plucker, "b t k p, b t p c -> b t k c")


def _flextok_attn_mask(n_patch: int, n_reg: int, device) -> Tensor:
    """Return the FlexTok mask over ``[patches ++ registers]`` (``True`` = row may attend col).

    Patches attend patches; registers attend all patches and earlier registers (causal); patches never
    attend registers.
    """
    S = n_patch + n_reg
    m = torch.zeros(S, S, dtype=torch.bool, device=device)
    m[:n_patch, :n_patch] = True
    m[n_patch:, :n_patch] = True
    m[n_patch:, n_patch:] = torch.tril(torch.ones(n_reg, n_reg, dtype=torch.bool, device=device))
    return m


class _FlexSelfAttnBlock(nn.Module):
    """Pre-norm ``[masked self-attn, gated-MLP]`` over the joint patch+register sequence.

    The 2D spatial RoPE rotates the patch positions only (q and k); registers are position-free.
    """

    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4, norm_eps: float = 1e-6):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.attn_norm = RMSNorm(dim, eps=norm_eps)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.o = nn.Linear(dim, dim)
        self.mlp_norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = GatedMLP(hidden_size=dim, intermediate_size=ffn_mult * dim, hidden_act="swish")

    def forward(self, x: Tensor, attn_mask: Tensor, n_patch: int, rope2d: RoPE2D | None = None) -> Tensor:
        b, s = x.shape[0], x.shape[1]
        xn = self.attn_norm(x)
        q = self.q_norm(self.q(xn).view(b, s, self.num_heads, self.head_dim))
        k = self.k_norm(self.k(xn).view(b, s, self.num_heads, self.head_dim))
        v = self.v(xn).view(b, s, self.num_heads, self.head_dim)

        if rope2d is not None:
            q = torch.cat([rope2d(q[:, :n_patch]), q[:, n_patch:]], dim=1)
            k = torch.cat([rope2d(k[:, :n_patch]), k[:, n_patch:]], dim=1)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (b, heads, S, head_dim)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o(o.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class FlexTokFramePooler(nn.Module):
    """FlexTok-style pooler (arXiv:2502.13967): joint masked self-attention over ``[patches ++ registers]``.

    ``pool_K`` learnable register tokens are appended to the ``ppf`` patches and one masked self-attention
    runs over both (:func:`_flextok_attn_mask`); the register slice is the pooled output. Same shapes as
    :class:`FramePooler`; its causal register mask subsumes ``causal_sa``.

    Args:
        dim: Model width.
        num_heads: Attention heads.
        ppf: Patches per frame.
        pool_K: Register (pooled) tokens per frame.
        depth: Masked self-attention blocks.
        norm_eps: RMSNorm epsilon.
        rope_hw: ``(H, W)`` patch grid for the 2D RoPE on the patch q/k; None = position-agnostic.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ppf: int,
        pool_K: int,
        depth: int = 2,
        norm_eps: float = 1e-5,
        rope_hw: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.ppf = int(ppf)
        self.pool_K = int(pool_K)
        self.rope_hw = tuple(rope_hw) if rope_hw is not None else None
        self.registers = nn.Parameter(torch.zeros(self.pool_K, dim))
        nn.init.trunc_normal_(self.registers, std=0.02)
        self.blocks = nn.ModuleList(
            [_FlexSelfAttnBlock(dim, num_heads, norm_eps=norm_eps) for _ in range(depth)]
        )
        self.out_norm = RMSNorm(dim, eps=norm_eps)
        self.rope2d = RoPE2D(dim // num_heads, self.rope_hw) if self.rope_hw is not None else None

    def forward(self, patches: Tensor) -> Tensor:
        """Pool ``(B, T, ppf, dim)`` patches to ``(B, T, pool_K, dim)``."""
        B, T = patches.shape[:2]
        p = rearrange(patches, "b t p d -> (b t) p d")
        reg = repeat(self.registers, "k d -> bt k d", bt=B * T)
        x = torch.cat([p, reg], dim=1)  # (bt, ppf + pool_K, dim)
        mask = _flextok_attn_mask(self.ppf, self.pool_K, x.device)

        for blk in self.blocks:
            x = blk(x, mask, self.ppf, self.rope2d)

        reg_out = self.out_norm(x[:, self.ppf :])
        return rearrange(reg_out, "(b t) k d -> b t k d", b=B, t=T)


class FrameDetokenizer(nn.Module):
    """Un-pool ``pool_K`` per-frame read tokens back to ``ppf`` patch features with learned patch queries.

    Args:
        dim: Model width.
        num_heads: Attention heads.
        ppf: Patches per frame.
        depth: Cross-attention blocks.
        norm_eps: RMSNorm epsilon.
        pose_cond_dim: If > 0, a per-frame pose vector of this width is projected (zero-init by the model)
            onto every patch query.
        ray_cond_dim: If > 0, a per-patch target-ray feature of this width is projected (zero-init) onto
            its own patch query, so each output patch knows which target ray it renders.
        tiles: ``(rows, cols)`` of the pooler's tiling: every patch query is seeded with a projection
            (zero-init) of its own tile's read token. Needs ``grid_hw``.
        grid_hw: ``(gh, gw)`` patch grid.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ppf: int,
        depth: int = 2,
        norm_eps: float = 1e-5,
        pose_cond_dim: int = 0,
        ray_cond_dim: int = 0,
        tiles: tuple[int, int] | None = None,
        grid_hw: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.ppf = int(ppf)
        self.pose_cond_dim = int(pose_cond_dim)
        self.ray_cond_dim = int(ray_cond_dim)
        self.patch_queries = nn.Parameter(torch.zeros(self.ppf, dim))
        nn.init.trunc_normal_(self.patch_queries, std=0.02)
        if self.pose_cond_dim > 0:
            self.pose_proj = nn.Linear(self.pose_cond_dim, dim, bias=False)
        if self.ray_cond_dim > 0:
            self.ray_proj = nn.Linear(self.ray_cond_dim, dim, bias=False)
        self.tiles = tuple(int(t) for t in tiles) if tiles is not None else None
        if self.tiles is not None:
            assert grid_hw is not None, "tiles need grid_hw"
            perm = tile_patch_perm(grid_hw, self.tiles)  # patch index -> tile-major order
            p_tile = self.ppf // (self.tiles[0] * self.tiles[1])
            tile_of_patch = torch.empty(self.ppf, dtype=torch.long)
            tile_of_patch[perm] = torch.arange(self.ppf) // p_tile
            self.register_buffer("tile_of_patch", tile_of_patch, persistent=False)
            self.tile_proj = nn.Linear(dim, dim, bias=False)

        self.blocks = nn.ModuleList(
            [_CrossBlock(dim, num_heads, self_attn=False, norm_eps=norm_eps) for _ in range(depth)]
        )
        self.out_norm = RMSNorm(dim, eps=norm_eps)

    def forward(self, reads: Tensor, pose: Tensor | None = None, rays: Tensor | None = None) -> Tensor:
        """Un-pool ``(B, T, pool_K, dim)`` reads to ``(B, T, ppf, dim)`` patch features.

        ``pose`` is ``(B, T, pose_cond_dim)`` and ``rays`` is ``(B, T, ppf, ray_cond_dim)``.
        """
        B, T = reads.shape[:2]
        assert (pose is not None) == (self.pose_cond_dim > 0), "pose iff pose_cond_dim > 0"
        assert (rays is not None) == (self.ray_cond_dim > 0), "rays iff ray_cond_dim > 0"

        kv = rearrange(reads, "b t k d -> (b t) k d")
        q = repeat(self.patch_queries, "p d -> bt p d", bt=B * T)
        if pose is not None:
            q = q + rearrange(self.pose_proj(pose), "b t d -> (b t) 1 d")
        if rays is not None:
            q = q + rearrange(self.ray_proj(rays.to(q.dtype)), "b t p d -> (b t) p d")
        if self.tiles is not None:
            q = q + self.tile_proj(kv[:, self.tile_of_patch])

        # SMART_DETOK_ROW_CHUNK=<n> (evaluation only): run the blocks over the (b t) rows n at a time to
        # bound memory on long clips.
        chunk = int(os.environ.get("SMART_DETOK_ROW_CHUNK", "0") or 0)
        if chunk <= 0 or q.shape[0] <= chunk:
            for blk in self.blocks:
                q = blk(q, kv)
        else:
            outs = []
            for qc, kvc in zip(q.split(chunk), kv.split(chunk), strict=True):
                for blk in self.blocks:
                    qc = blk(qc, kvc)
                outs.append(qc)
            q = torch.cat(outs)

        q = self.out_norm(q)
        return rearrange(q, "(b t) p d -> b t p d", b=B, t=T)


def nested_prefix_mask(
    content_pooled: Tensor, mask_token: Tensor, active: bool, keep_k: int | None = None
) -> Tensor:
    """Apply FlexTok nested-prefix dropout: replace tokens ``[k:pool_K]`` with ``mask_token``.

    ``k`` is drawn per ``(batch, frame)`` from the powers of two ``<= pool_K`` when ``active``, so every
    prefix is a usable code; ``keep_k`` fixes the prefix for all frames. With neither set the input passes
    through.
    """
    if keep_k is None and not active:
        return content_pooled

    B, T, Kk, dim = content_pooled.shape
    device = content_pooled.device

    if keep_k is not None:
        k = torch.full((B, T), int(keep_k), device=device, dtype=torch.long).clamp_(1, Kk)
    else:
        pows = [p for p in (1, 2, 4, 8, 16, 32, 64, 128) if p <= Kk]
        pt = torch.tensor(pows, device=device)
        k = pt[torch.randint(0, len(pows), (B, T), device=device)]  # (B, T) kept-prefix length

    drop = torch.arange(Kk, device=device)[None, None, :] >= k[:, :, None]  # (B, T, pool_K)
    mask = mask_token.to(content_pooled.dtype).view(1, 1, 1, dim)
    return torch.where(drop[..., None], mask, content_pooled)


def get_pooler(
    pool_flextok: bool,
    dim: int,
    num_heads: int,
    ppf: int,
    pool_K: int,
    depth: int = 2,
    norm_eps: float = 1e-5,
    rope_hw: tuple[int, int] | None = None,
    causal_sa: bool = False,
    sa_post: bool = False,
    tiles: tuple[int, int] | None = None,
) -> FlexTokFramePooler | FramePooler:
    """Build :class:`FlexTokFramePooler` (``pool_flextok``) or :class:`FramePooler`.

    The remaining arguments are forwarded. ``causal_sa``, ``sa_post`` and ``tiles`` apply to
    :class:`FramePooler` only (the FlexTok register mask is already causal).
    """
    if pool_flextok:
        assert not sa_post and tiles is None, (
            "sa_post / tiles are FramePooler knobs; FlexTok has no SA/CA split"
        )
        return FlexTokFramePooler(dim, num_heads, ppf, pool_K, depth, norm_eps, rope_hw=rope_hw)

    return FramePooler(
        dim,
        num_heads,
        ppf,
        pool_K,
        depth,
        norm_eps,
        rope_hw=rope_hw,
        causal_sa=causal_sa,
        sa_post=sa_post,
        tiles=tiles,
    )
