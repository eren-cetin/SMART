"""Typed readers for the ``model`` config block of a memory.

Each dataclass lists every config key the model constructor reads, with its default;
:meth:`HParams.from_cfg` reads and casts them in one place.

Casting rules: a key present with ``null`` is ``None`` for optional fields and goes through the cast
otherwise (so a null bool is False and a null int raises); fields marked ``or_default`` treat ``0`` /
``null`` as unset.
"""

from __future__ import annotations

import types
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Union, get_args, get_origin, get_type_hints

from omegaconf import DictConfig


def _or_default(default):
    return field(default=default, metadata={"or_default": True})


def _temporal_kt(v):
    return v if v in (None, "fold") else int(v)


def _cast(v, tp):
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        inner = [a for a in get_args(tp) if a is not type(None)]
        if v is None:
            return None
        assert len(inner) == 1, f"ambiguous union {tp}; give the field an explicit cast"
        return _cast(v, inner[0])
    if origin in (tuple, list):
        elem = get_args(tp)[0]
        return origin(_cast(x, elem) for x in v)
    if tp is Any:
        return v
    return tp(v)


@dataclass(kw_only=True)
class HParams:
    """Base reader: fields are config keys, annotations are the casts."""

    @classmethod
    def from_cfg(cls, cfg: DictConfig):
        """Read every field from ``cfg``; a field without a default is a required key."""
        hints = get_type_hints(cls)
        kw = {}
        for f in fields(cls):
            if f.default is not MISSING:
                default = f.default
            elif f.default_factory is not MISSING:
                default = f.default_factory()
            else:
                default = MISSING

            v = cfg[f.name] if default is MISSING else cfg.get(f.name, default)
            if f.metadata.get("or_default"):
                v = v or default

            cast = f.metadata.get("cast")
            kw[f.name] = cast(v) if cast is not None else _cast(v, hints[f.name])

        return cls(**kw)


@dataclass(kw_only=True)
class MemoryHParams(HParams):
    """Architecture-independent keys: width, depth, the latent grid and the pooled tokenizer."""

    dim: int
    num_layers: int
    norm_eps: float = 1e-5
    # Memory-layer heads; ssm_num_heads takes precedence, num_heads is an alias.
    ssm_num_heads: int | None = None
    num_heads: int | None = None
    # Pooler / detok heads; None = the memory's head count.
    pool_num_heads: int | None = None
    latent_ch: int = 16
    latent_h: int = 8
    latent_w: int = 8
    patch_size: tuple[int, ...] = (1, 1, 1)
    frames_per_chunk: int = 1  # read by the trainer
    # Pooled tokenizer: pool_K write tokens per frame instead of one per patch.
    pool_K: int | None = None
    pool_depth: int = 2
    detok_depth: int = 2
    pool_rope: bool = False  # 2D RoPE on the pooler's patch keys instead of the additive spatial code
    pool_causal_sa: bool = False  # causal self-attn over the pooled tokens (a prefix is a valid code)
    pool_sa_post: bool = False  # pooled-token self-attn after the cross-attn
    pool_tiles: tuple[int, ...] | None = None  # token k = a fixed image tile of the patch grid
    use_pos_t: bool = True  # additive sinusoidal temporal tag on the content stream
    conf_head: bool = False  # DUSt3R-style per-pixel confidence head
    norm_affine_fp32: bool = False  # keep RMSNorm gains fp32 under bf16 params (else updates round away)
    checkpoint_tokenizer: bool = False  # activation-checkpoint the poolers and detok too
    detok_ckpt_frames: int = 0  # frames per detok checkpoint (0 = the whole clip in one)


@dataclass(kw_only=True)
class PluckerAddressHParams(MemoryHParams):
    """Keys of the ``PluckerEncoder`` address path: ray field -> content grid -> pooled -> heads."""

    ssm_head_dim: int | None = None  # None = dim // heads
    plucker_encoder: bool = False
    plucker_encoder_in_res: int = 64  # pixel resolution the rays are cast at
    pose_fourier_bands: int = 0
    plucker_encoder_fourier_bands: int | None = None  # None = pose_fourier_bands
    plucker_encoder_dim: int = 64
    plucker_encoder_res_blocks: int = 1
    plucker_encoder_input: str = "plucker"  # plucker | origin_dir | footprint
    plucker_origin_bands: int = _or_default(8)
    plucker_dir_bands: int = _or_default(4)
    plucker_origin_scale: float = _or_default(16.0)
    plucker_lift_fp32: bool = False
    plucker_norm_moments: bool = False
    plucker_footprint_depths: list[float] = field(default_factory=lambda: [2.0, 4.0, 8.0, 16.0])
    plucker_footprint_bands: int = _or_default(0)
    # Encoder temporal kernel: None = derived (3 folded, 1 pixel), "fold" = kt 2 on the strided folds.
    plucker_temporal_kt: int | str | None = field(default=None, metadata={"cast": _temporal_kt})
    plucker_encoder_temporal_fold: bool = True  # false = stride-1 latents, one camera per frame
    cam_trans_scale: float = _or_default(1.0)  # camera translation divisor applied once at the boundary
    pose_decoder: bool = False  # address pose read-out for the auxiliary pose loss
    pose_decoder_n_poses: int | None = None  # None = 1 in pixel space, 4 under the Wan fold


@dataclass(kw_only=True)
class SlotHParams(PluckerAddressHParams):
    """Every ``model`` key :class:`SlotMemory` reads."""

    num_slots: int
    topk: int
    patch_size: tuple[int, ...] = (1, 2, 2)
    router_hidden: Any = None
    router_type: str = "lin"  # lin | grid | footprint_grid
    grid_cell_size: float = 1.0
    grid_yaw_bins: int = 4
    grid_multires: bool = True
    grid_token_hash: bool = False
    grid_hash: str = "xor"
    read_scale_mult: float = _or_default(1.0)
    read_cosine: bool = False  # scaled-cosine read; ignores read_scale_mult
    read_cosine_scale: float | None = None  # None = sqrt(head_dim)
    read_learnable_temp: bool = False
    read_temp_clamp: bool = True  # clamp the learned read temperature to [0.25, 8] x init; False = off
    read_act_center: bool = False
    gta_value_warp: bool = False  # SE(3)-canonicalize gta_se3_dim value channels
    gta_qk_warp: bool = False  # the score-side Q/K warp too
    gta_se3_dim: int = 0
    gta_trans_coeff_init: float = 0.01
    plucker_hidden: int = 128
    spatial_code_dim: int = 32
    add_gumbel_noise: bool = True
    router_score: str = "sigmoid"
    router_topk_on_logits: bool = False  # rank top-k by raw fp32 logits
    router_weight_norm: bool = True  # sum-normalize the sigmoid top-k weights
    router_score_fp32: bool = False
    decay_type: str = "Mamba2"  # Mamba2 | GLA
    gate_logit_normalizer: float = 8.0
    ffn_dim: int | None = None
    v_silu: bool = True
    decouple_write_gate: bool = False
    factored_slots: bool = False
    decay_floor: float | None = None
    qk_proj: str = "none"  # none | tied | untied | full_untied
    temporal_rope: bool = False
    temporal_rope_dim: int = 32
    pool_token_dropout: bool = False  # FlexTok-style nested-prefix dropout on the write tokens
    pool_flextok: bool = False  # FlexTok-style joint pooler instead of the Perceiver pooler
    detok_tiles: bool = False  # seed each patch query with its own tile's read token
    addr_geo: bool = False  # address = one Linear of the tile ray code
    addr_head_geo: bool = False  # heads [0, H/2) geometric, [H/2, H) encoder address
    detok_pose_cond: bool = False
    detok_ray_cond: bool = False
    detok_ray_bands: int = 4
    plucker_value: bool = False  # Fourier-lifted rays added to the content stream
    read_pose_attn: bool = False  # within-frame cross-attn over the read tokens
    read_pose_prope: bool = False
    value_pose_channels: int = _or_default(0)
    read_pose_exact: bool = False
    pool_recon_aux: bool = False  # memory-free write-token decoder sharing the head
    pool_recon_frames: int = 0  # training: random frames per clip that decoder decodes (0 = every frame)
    hier_write: bool = False
    query_cond: bool = False
    ray_addr: bool = False  # RayPooler per-region ray addresses
    plucker_encoder_pose_bypass: bool = False  # raw-pose Linear added onto the encoder address
    plucker_tile_bypass: bool = False  # Linear(9) of the tile ray code added onto the address
    plucker_tile_bypass_gain: float = _or_default(1.0)
    plucker_tile_bypass_split: bool = False  # direction heads / footprint heads
    addr_whiten_pre_bypass: bool = False  # expose the pre-bypass address for the VICReg terms
    footprint_route_depths: list[float] = field(default_factory=lambda: [2.0, 4.0, 8.0, 16.0])
    content_key_dim: int = _or_default(0)  # PRoPE content-key block of the key
    write_key: str = "pose"  # write key and router input: "pose", "mixed" (half content) or "content"
    warped_const_seed: bool = False  # learned constant seed placed in the target frame via SE(3)
    seed_per_region: bool = False
