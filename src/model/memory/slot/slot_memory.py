"""Geometry-addressed slot memory: a Gated-Slot-Attention (GSA) memory over latent patches.

Frame-major patch tokens are written into the slot recurrence under camera-geometry addresses (keys and
routing) and read back with a query naming a target frame's pose: a future target is a prediction, a past
one a recall. Values come from a fixed content stream so each frame is stored at its own address; the
residual stream is the prediction, seeded by the query and refined across the layers. Built on the ``fla``
GSA kernel, which returns the per-token read directly.
"""

from __future__ import annotations

import math

import torch
from einops import rearrange
from fla.modules import RMSNorm
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from wan.modules.model import WanRMSNorm

from src.data.frames import address_fold, infer_fold
from src.model.camera.plucker import compute_plucker_tokens
from src.model.embeddings.gta import pose_code, se3_value_reps, to_token_reps, unwarp_output

from ..base import MemoryBase
from ..hparams import SlotHParams
from .address_embedding import AddressEmbedder, PluckerEncoder, PoseDecoder, _RMSNorm3d, tile_ray_code
from .grid_router import footprint_route_cells, grid_route_cells
from .pooling import FrameDetokenizer, FramePooler, RayPooler, get_pooler, nested_prefix_mask
from .slot_layer import SlotLayer


class SlotMemory(MemoryBase):
    """Geometry-addressed slot memory: write content by pose, read targets by pose.

    Args:
        cfg: The ``model`` block of a memory config (``configs/maze/memory.yaml``).
    """

    blocks: list[SlotLayer]
    plucker_value_freqs: Tensor

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        c = SlotHParams.from_cfg(cfg)
        # The build order fixes the state_dict key order and the init RNG order, so it must not change.
        self._read_hparams(c)
        self._build_tokenizer(c)
        self._build_seed(c)
        self._build_pooled_path(c)
        self._build_blocks(c)
        self._build_heads(c)

        # Norm gains start at 1.0, where the bf16 spacing is far larger than an Adam step: they are kept
        # fp32 (see _apply), otherwise their updates round away.
        if c.norm_affine_fp32:
            for m in self.modules():
                for attr in ("weight", "gamma"):
                    p = getattr(m, attr, None)
                    if isinstance(m, RMSNorm | WanRMSNorm | _RMSNorm3d) and p is not None:
                        p._no_weight_decay = True

        self.compute_read_entropy = False  # set by the trainer when train.lambda_read_entropy > 0
        # The activations of the poolers and the detokenizer scale with ppf * T (those of the blocks with
        # pool_K * T), so on long clips they are the memory peak; checkpointing them bounds it.
        self.checkpoint_tokenizer = c.checkpoint_tokenizer
        self.detok_ckpt_frames = int(c.detok_ckpt_frames)
        self.gradient_checkpointing = False
        self.init_weights()

    def _read_hparams(self, c: SlotHParams) -> None:
        """Copy the hyperparameters onto the model, derive the widths and check their combinations."""
        self.dim = c.dim
        self.num_heads = int(c.ssm_num_heads or c.num_heads)
        # head_dim is decoupled from dim (null = dim // heads); inner = heads * head_dim is the GSA width.
        if c.ssm_head_dim is None:
            assert self.dim % self.num_heads == 0, f"dim {self.dim} % ssm_num_heads {self.num_heads} != 0"
            self.head_dim = self.dim // self.num_heads
        else:
            self.head_dim = c.ssm_head_dim

        self.inner = self.num_heads * self.head_dim
        self.pool_num_heads = int(c.pool_num_heads or self.num_heads)
        # The chunk_gsa backward kernel autotunes BV in {64, 128} without clamping: with head_dim < 64 it
        # reads a [BV, BK] tile out of a head_dim-row state (CUDA "illegal instruction").
        assert self.head_dim >= 64, (
            f"head_dim={self.head_dim} < 64 crashes fla chunk_gsa backward (BV in {{64,128}} > V=head_dim). "
            f"Use num_heads <= {self.dim // 64} at dim={self.dim}."
        )

        self.num_slots = c.num_slots
        self.num_layers = c.num_layers
        self.topk = c.topk  # may come from the topk_from_ratio resolver
        self.router_hidden = c.router_hidden
        self.router_type = c.router_type
        self.grid_cell_size = c.grid_cell_size
        self.grid_yaw_bins = c.grid_yaw_bins
        self.grid_multires = c.grid_multires
        self.grid_token_hash = c.grid_token_hash
        self.grid_hash = c.grid_hash
        self.read_scale_mult = c.read_scale_mult
        self.read_cosine = c.read_cosine
        self.read_cosine_scale = c.read_cosine_scale
        self.read_learnable_temp = c.read_learnable_temp
        self.gta_value_warp = c.gta_value_warp
        self.gta_qk_warp = c.gta_qk_warp
        self.gta_se3_dim = c.gta_se3_dim
        self.gta_trans_coeff_init = c.gta_trans_coeff_init
        self.plucker_hidden = c.plucker_hidden
        self.spatial_code_dim = c.spatial_code_dim
        self.pose_fourier_bands = c.pose_fourier_bands
        self.add_gumbel_noise = c.add_gumbel_noise
        self.router_score = c.router_score
        self.router_topk_on_logits = c.router_topk_on_logits
        self.router_weight_norm = c.router_weight_norm
        self.router_score_fp32 = c.router_score_fp32
        self.decay_type = c.decay_type
        self.gate_logit_normalizer = c.gate_logit_normalizer
        self.ffn_dim = c.ffn_dim
        self.norm_eps = c.norm_eps
        self.v_silu = c.v_silu
        self.decouple_write_gate = c.decouple_write_gate
        self.factored_slots = c.factored_slots
        self.decay_floor = c.decay_floor
        self.qk_proj_mode = c.qk_proj

        # Temporal RoPE on the GSA read: partial 1D rotary, key by write frame and query by target frame.
        self.temporal_rope = c.temporal_rope
        self.temporal_rope_dim = c.temporal_rope_dim if self.temporal_rope else 0
        if self.temporal_rope:
            assert 0 < self.temporal_rope_dim <= self.head_dim and self.temporal_rope_dim % 2 == 0, (
                f"temporal_rope_dim {self.temporal_rope_dim} must be even and in (0, head_dim={self.head_dim}]"
            )

        self.pool_K = c.pool_K
        self.pool_depth = c.pool_depth
        self.detok_depth = c.detok_depth
        self.pool_causal_sa = c.pool_causal_sa
        self.pool_token_dropout = c.pool_token_dropout
        self.pool_flextok = c.pool_flextok
        self.pool_sa_post = c.pool_sa_post
        assert not (self.pool_flextok and self.pool_sa_post), "pool_sa_post is a FramePooler knob"
        self.pool_tiles = c.pool_tiles
        self.detok_tiles = c.detok_tiles
        self.addr_geo = c.addr_geo
        self.addr_head_geo = c.addr_head_geo
        assert not ((self.detok_tiles or self.addr_geo or self.addr_head_geo) and self.pool_tiles is None), (
            "detok_tiles / addr_geo / addr_head_geo need model.pool_tiles"
        )
        assert not (self.addr_head_geo and self.addr_geo), "addr_head_geo and addr_geo are exclusive"
        self.detok_pose_cond = c.detok_pose_cond
        assert not (self.detok_pose_cond and self.pool_K is None), "detok_pose_cond needs the pooled path"
        self.detok_ray_cond = c.detok_ray_cond
        self.detok_ray_bands = c.detok_ray_bands
        assert not (self.detok_ray_cond and self.pool_K is None), "detok_ray_cond needs the pooled path"
        # Evaluation-time pooled-token budget: keep only the first eval_keep_k tokens per frame.
        self.eval_keep_k: int | None = None
        self.pool_rope = c.pool_rope and self.pool_K is not None
        self.use_pos_t = c.use_pos_t

        self.plucker_value = c.plucker_value
        self.read_pose_attn = c.read_pose_attn
        self.read_pose_prope = c.read_pose_prope and self.read_pose_attn
        self.value_pose_channels = c.value_pose_channels
        self.read_pose_exact = c.read_pose_exact
        self.pool_recon_aux = c.pool_recon_aux
        self.pool_recon_frames = int(c.pool_recon_frames)

        self.hier_write = c.hier_write
        assert not self.hier_write, "hier_write requires the pose-address path"
        self.query_cond = c.query_cond
        assert not self.query_cond, "query_cond requires the pose-address path"
        self.ray_addr = c.ray_addr
        if self.ray_addr:
            assert self.pool_K is not None, "ray_addr requires the pooled path (pool_K set)"

        self.plucker_encoder = c.plucker_encoder
        self.plucker_in_res = c.plucker_encoder_in_res
        self.plucker_encoder_fourier_bands = c.plucker_encoder_fourier_bands
        self.plucker_pose_bypass = c.plucker_encoder_pose_bypass
        self.plucker_tile_bypass = c.plucker_tile_bypass
        self.plucker_tile_bypass_gain = c.plucker_tile_bypass_gain
        self.plucker_tile_bypass_split = c.plucker_tile_bypass_split
        self.addr_whiten_pre_bypass = c.addr_whiten_pre_bypass
        self.plucker_encoder_input = c.plucker_encoder_input
        self.plucker_origin_bands = c.plucker_origin_bands
        self.plucker_dir_bands = c.plucker_dir_bands
        self.plucker_origin_scale = c.plucker_origin_scale
        self.plucker_footprint_depths = c.plucker_footprint_depths
        self.plucker_footprint_bands = c.plucker_footprint_bands
        # Applied once at the model boundary (build_write_side): rays, SE(3) warps, detokenizer rays and every
        # coarse reader then share one unit. With it on, set plucker_origin_scale to 1 so the origin is not
        # divided twice.
        self.cam_trans_scale = c.cam_trans_scale
        assert self.cam_trans_scale == 1.0 or self.router_type != "grid", (
            "cam_trans_scale rescales camera positions; router_type=grid cells are sized in blocks"
        )
        self.footprint_route_depths = c.footprint_route_depths
        if self.router_type == "footprint_grid":
            assert self.pool_tiles is not None, "router_type=footprint_grid needs model.pool_tiles"
        self.plucker_temporal_kt = c.plucker_temporal_kt
        self.plucker_encoder_temporal_fold = c.plucker_encoder_temporal_fold
        if self.plucker_encoder:
            assert self.pool_K is not None, "plucker_encoder requires the pooled path (pool_K set)"
            assert not self.ray_addr, "plucker_encoder and ray_addr are alternative address builders"

        # Block-structured content keys (camera-warped content channels); see SlotLayer.
        self.content_key_dim = c.content_key_dim
        self.pose_dim = self.head_dim - self.content_key_dim
        if self.content_key_dim > 0:
            assert self.gta_value_warp, "content_key_dim needs gta_value_warp (SE(3) reps + trans_coeff)"
            assert not (self.gta_qk_warp or self.temporal_rope or self.read_cosine), (
                "content_key_dim is incompatible with gta_qk_warp / temporal_rope / read_cosine"
            )

    def _build_tokenizer(self, c: SlotHParams) -> None:
        """Build the patch embedding, the per-patch spatial code and the unpooled address embedder."""
        self.latent_ch = c.latent_ch
        self.latent_h = c.latent_h
        self.latent_w = c.latent_w
        self.patch_size = c.patch_size
        ph_t, ph_h, ph_w = self.patch_size

        assert ph_t == 1, f"temporal patching unsupported; got {self.patch_size}"

        self.patch_grid = (self.latent_h // ph_h, self.latent_w // ph_w)
        self.patches_per_frame = self.patch_grid[0] * self.patch_grid[1]
        self.ppf = self.patches_per_frame
        self.frames_per_chunk = c.frames_per_chunk  # read by the trainer

        self.patch_embedding = nn.Conv3d(
            self.latent_ch, self.dim, kernel_size=self.patch_size, stride=self.patch_size
        )

        # Under pool_rope the pooler's 2D RoPE carries spatial position; an unused parameter would make DDP
        # fail.
        self.use_pos_spatial = not self.pool_rope
        if self.use_pos_spatial:
            self.pos_spatial = nn.Parameter(torch.zeros(self.ppf, self.dim))
            nn.init.normal_(self.pos_spatial, std=0.02)

        # Per-patch address embedder of the unpooled path; the pooled path builds its address below.
        if self.pool_K is None:
            self.addr_embed = AddressEmbedder(
                self.num_heads,
                self.pose_dim,  # addresses live on the pose block (== head_dim when content_key_dim=0)
                self.ppf,
                self.spatial_code_dim,
                hidden=self.plucker_hidden,
                fourier_bands=self.pose_fourier_bands,
            )

    def _build_seed(self, c: SlotHParams) -> None:
        """Build the prediction-stream seed (see :meth:`_seed`)."""
        self.warped_const_seed = c.warped_const_seed
        # The per-frame warp cannot tell a frame's pool_K tokens apart; seed_per_region gives each its own
        # constant.
        self.seed_per_region = c.seed_per_region
        if self.seed_per_region:
            assert self.warped_const_seed and self.pool_K is not None, (
                "seed_per_region needs warped_const_seed on the pooled path"
            )

        seed_in = self.inner if self.warped_const_seed else self.num_heads * self.pose_dim
        self.q_seed = nn.Linear(seed_in, self.dim, bias=False)
        if self.warped_const_seed:
            seed_shape = (self.pool_K, self.inner) if self.seed_per_region else (self.inner,)
            self.seed_emb = nn.Parameter(torch.randn(seed_shape) * 0.02)
            self.seed_trans_coeff = nn.Parameter(torch.tensor([c.gta_trans_coeff_init]))
            self.seed_trans_coeff._no_weight_decay = True  # like every GTA scalar: no decay, fp32 (_apply)

    def _build_pooled_path(self, c: SlotHParams) -> None:
        """Build the pooled write side: content pooler, detokenizer and the pooled address builders."""
        if self.pool_K is not None:
            if self.pool_tiles is not None:
                assert not self.pool_flextok and self.pool_rope and self.plucker_encoder, (
                    "pool_tiles needs the FramePooler with pool_rope and the plucker_encoder address path"
                )
                assert self.pool_tiles[0] * self.pool_tiles[1] == self.pool_K, (
                    f"pool_tiles {self.pool_tiles} must multiply to pool_K {self.pool_K}"
                )
            self.pooler = get_pooler(
                self.pool_flextok,
                self.dim,
                self.pool_num_heads,
                self.ppf,
                self.pool_K,
                depth=self.pool_depth,
                norm_eps=self.norm_eps,
                rope_hw=self.patch_grid if self.pool_rope else None,
                causal_sa=self.pool_causal_sa,  # FramePooler only; the FlexTok register mask is already causal
                sa_post=self.pool_sa_post,
                tiles=self.pool_tiles,
            )

            self.detok = FrameDetokenizer(
                self.dim,
                self.pool_num_heads,
                self.ppf,
                depth=self.detok_depth,
                norm_eps=self.norm_eps,
                pose_cond_dim=self.num_heads * self.pose_dim if self.detok_pose_cond else 0,
                ray_cond_dim=3 * (1 + 2 * self.detok_ray_bands) if self.detok_ray_cond else 0,
                tiles=self.pool_tiles if self.detok_tiles else None,
                grid_hw=self.patch_grid,
            )
            if self.detok_ray_cond:  # NeRF bands for the unit ray direction (bounded, alias-free)
                self.register_buffer(
                    "detok_ray_freqs", (2.0 ** torch.arange(self.detok_ray_bands)) * math.pi, persistent=False
                )
            if self.pool_recon_aux:  # memory-free write-token decoder (shares the output head)
                self.pool_recon_detok = FrameDetokenizer(
                    self.dim, self.pool_num_heads, self.ppf, depth=1, norm_eps=self.norm_eps
                )
            if self.plucker_encoder and self.addr_head_geo:
                # Geometric address for the first H/2 heads; the encoder below feeds the rest.
                assert self.num_heads % 2 == 0, "addr_head_geo needs an even head count"
                self.addr_geo_net = nn.Linear(9, (self.num_heads // 2) * self.pose_dim)
            if self.plucker_encoder and self.addr_geo:
                self.addr_geo_net = nn.Linear(9, self.num_heads * self.pose_dim)
            elif self.plucker_encoder:
                self.plucker_enc = PluckerEncoder(
                    out_ch=self.dim,
                    grid=self.patch_grid,
                    base=c.plucker_encoder_dim,
                    num_res_blocks=c.plucker_encoder_res_blocks,
                    temporal_reduction=address_fold(self),
                    in_res=self.plucker_in_res,
                    fourier_bands=(
                        self.pose_fourier_bands
                        if self.plucker_encoder_fourier_bands is None
                        else self.plucker_encoder_fourier_bands
                    ),
                    input_mode=self.plucker_encoder_input,
                    origin_bands=self.plucker_origin_bands,
                    dir_bands=self.plucker_dir_bands,
                    origin_scale=self.plucker_origin_scale,
                    temporal_kt=self.plucker_temporal_kt,
                    lift_fp32=c.plucker_lift_fp32,
                    norm_moments=c.plucker_norm_moments,
                    footprint_depths=[d / self.cam_trans_scale for d in self.plucker_footprint_depths],
                    footprint_bands=self.plucker_footprint_bands,
                )
                self.addr_pooler = FramePooler(
                    self.dim,
                    self.pool_num_heads,
                    self.ppf,
                    self.pool_K,
                    depth=self.pool_depth,
                    norm_eps=self.norm_eps,
                    rope_hw=self.patch_grid if self.pool_rope else None,
                    sa_post=self.pool_sa_post,
                    tiles=self.pool_tiles,  # same tile map as the content pooler
                )
                self.addr_proj = nn.Linear(self.dim, self.num_heads * self.pose_dim)
                if self.plucker_pose_bypass:
                    self.addr_bypass = nn.Linear(6, self.num_heads * self.pose_dim, bias=False)
                if self.plucker_tile_bypass:
                    assert self.pool_tiles is not None, "plucker_tile_bypass needs model.pool_tiles"
                    self.addr_tile_bypass = nn.Linear(9, self.num_heads * self.pose_dim, bias=False)
                    if self.plucker_tile_bypass_split:
                        assert self.num_heads % 2 == 0, "plucker_tile_bypass_split needs an even head count"
                        mask = torch.zeros(self.num_heads, 9)
                        mask[: self.num_heads // 2, :3] = 1.0  # direction heads
                        mask[self.num_heads // 2 :, 3:] = 1.0  # footprint heads
                        self.register_buffer("tile_bypass_mask", mask, persistent=False)

            else:
                self.addr_embed_pool = AddressEmbedder(
                    self.num_heads,
                    self.pose_dim,
                    self.pool_K,  # learned region codes replace the ppf spatial codes
                    self.spatial_code_dim,
                    hidden=self.plucker_hidden,
                    fourier_bands=self.pose_fourier_bands,
                )
                if self.ray_addr:
                    self.ray_pooler = RayPooler(self.pool_K)

            if self.pool_token_dropout:  # FlexTok nested-dropout mask token
                self.pool_mask = nn.Parameter(torch.zeros(self.dim))
                nn.init.trunc_normal_(self.pool_mask, std=0.02)

            if self.plucker_value:  # Fourier-lifted per-patch plucker added to the content
                self.plucker_value_bands = self.pose_fourier_bands
                if self.plucker_value_bands > 0:
                    pv_freqs = (2.0 ** torch.arange(self.plucker_value_bands)) * math.pi
                    self.register_buffer("plucker_value_freqs", pv_freqs, persistent=False)
                    plk_in = 6 * (1 + 2 * self.plucker_value_bands)
                else:
                    plk_in = 6

                self.plucker_value_net = nn.Sequential(
                    nn.Linear(plk_in, self.plucker_hidden),
                    nn.SiLU(),
                    nn.Linear(self.plucker_hidden, self.dim),
                )

    def _build_blocks(self, c: SlotHParams) -> None:
        """Build the GSA slot-memory layers."""
        self.blocks = nn.ModuleList(
            [
                SlotLayer(
                    dim=self.dim,
                    num_heads=self.num_heads,
                    num_slots=self.num_slots,
                    topk=self.topk,
                    decay_type=self.decay_type,
                    gate_logit_normalizer=self.gate_logit_normalizer,
                    add_gumbel_noise=self.add_gumbel_noise,
                    router_score=self.router_score,
                    ffn_dim=self.ffn_dim,
                    norm_eps=self.norm_eps,
                    v_silu=self.v_silu,
                    decouple_write_gate=self.decouple_write_gate,
                    ppf=self.pool_K if self.pool_K is not None else self.ppf,
                    factored_slots=self.factored_slots,
                    decay_floor=self.decay_floor,
                    qk_proj_mode=self.qk_proj_mode,
                    temporal_rope_dim=self.temporal_rope_dim,
                    head_dim=self.head_dim,
                    router_hidden=self.router_hidden,
                    router_type=self.router_type,
                    read_scale_mult=self.read_scale_mult,
                    read_cosine=self.read_cosine,
                    read_cosine_scale=self.read_cosine_scale,
                    read_learnable_temp=self.read_learnable_temp,
                    read_temp_clamp=c.read_temp_clamp,
                    read_act_center=c.read_act_center,
                    gta_value_warp=self.gta_value_warp,
                    gta_qk_warp=self.gta_qk_warp,
                    gta_se3_dim=self.gta_se3_dim,
                    gta_trans_coeff_init=self.gta_trans_coeff_init,
                    read_pose_attn=self.read_pose_attn,
                    read_pose_prope=self.read_pose_prope,
                    value_pose_channels=self.value_pose_channels,
                    read_pose_exact=self.read_pose_exact,
                    # The last layer's content update feeds nothing; its unused c_proj would make DDP fail.
                    hier_write=self.hier_write and li < self.num_layers - 1,
                    query_cond=self.query_cond,
                    content_key_dim=self.content_key_dim,
                    write_key=c.write_key,
                    router_topk_on_logits=self.router_topk_on_logits,
                    router_weight_norm=self.router_weight_norm,
                    router_score_fp32=self.router_score_fp32,
                )
                for li in range(self.num_layers)
            ]
        )

    def _build_heads(self, c: SlotHParams) -> None:
        """Build the output head, the confidence head and the address pose decoder."""
        ph_t, ph_h, ph_w = self.patch_size
        latent_patch_dim = self.latent_ch * ph_t * ph_h * ph_w
        self.head = nn.Linear(self.dim, latent_patch_dim)

        # DUSt3R-style confidence: one raw logit per output pixel, conf = 1 + exp(raw).
        self.use_conf_head = c.conf_head
        if self.use_conf_head:
            self.conf_head = nn.Linear(self.dim, ph_h * ph_w)

        # Pose read-out of the address (train.lambda_addr_*); adds no parameters when off.
        self.use_pose_decoder = c.pose_decoder
        if self.use_pose_decoder:
            # Poses per latent frame: the Wan 4x fold group, or 1 in pixel space and on stride-1 latents.
            n_poses = 1 if self.latent_ch == 3 else 4
            self.pose_decoder = PoseDecoder(
                self.num_heads,
                self.pose_dim,
                n_poses=c.pose_decoder_n_poses if c.pose_decoder_n_poses is not None else n_poses,
            )

    def _init_arm_weights(self) -> None:
        """Apply zero and identity inits so every optional mechanism starts as a no-op."""
        if self.plucker_value:  # no ray contribution at start
            nn.init.zeros_(self.plucker_value_net[-1].weight)

        if self.detok_pose_cond:  # pose-blind at start
            nn.init.zeros_(self.detok.pose_proj.weight)

        if self.detok_tiles:  # plain detokenizer at start
            nn.init.zeros_(self.detok.tile_proj.weight)

        if self.detok_ray_cond:  # ray-blind at start
            nn.init.zeros_(self.detok.ray_proj.weight)

        if self.read_pose_attn:  # no within-frame refinement at start
            for blk in self.blocks:
                nn.init.zeros_(blk.xattn_o.weight)
                if self.read_pose_prope and not self.read_pose_exact:  # xi = 0 gives the identity camera
                    nn.init.zeros_(blk.cam_mlp[-1].weight)

        if self.hier_write:  # shared content across layers at start
            for blk in self.blocks:
                if blk.hier_write:
                    nn.init.zeros_(blk.c_proj.weight)

        if self.query_cond:  # pose-only read query at start
            for blk in self.blocks:
                nn.init.zeros_(blk.qh_proj.weight)

        if self.content_key_dim > 0:  # zero the query-content gate: a pure pose match at start
            for blk in self.blocks:
                nn.init.zeros_(blk.ck_q_norm.weight)

        if self.decouple_write_gate:  # uniform ~0.25 (sigmoid(-1.1)) and content-independent at start
            for blk in self.blocks:
                nn.init.zeros_(blk.s_proj.weight)
                nn.init.constant_(blk.s_proj.bias, -1.1)

        # Identity-init the read metrics (after the blanket Xavier init) so training starts at the plain read.
        if self.qk_proj_mode == "full_untied":
            eye_f = torch.eye(self.num_heads * self.pose_dim)
            with torch.no_grad():
                for blk in self.blocks:
                    blk.q_full.weight.copy_(eye_f)
                    blk.k_full.weight.copy_(eye_f)

        elif self.qk_proj_mode != "none":
            eye = torch.eye(self.pose_dim)  # the metric acts on the pose block (see _eye_metric)
            for blk in self.blocks:
                mats = [blk.qk_proj] if self.qk_proj_mode == "tied" else [blk.q_proj]
                if self.qk_proj_mode == "untied" and blk._write_key != "content":
                    mats.append(blk.k_proj)

                with torch.no_grad():
                    for w in mats:
                        w.copy_(eye.expand(self.num_heads, -1, -1))

    def _patchify_targets(self, latents: Tensor) -> Tensor:
        """Fold ground-truth latents into per-patch targets ``(B, T, ppf, C*ph*pw)``."""
        ph_h, ph_w = self.patch_size[1], self.patch_size[2]
        return rearrange(latents, "b t c (hp ph) (wp pw) -> b t (hp wp) (c ph pw)", ph=ph_h, pw=ph_w)

    def _address(self, c2w_norm: Tensor, K: Tensor, device, dtype) -> Tensor:
        """Return the per-patch geometry address ``(B, T, ppf, H, head_dim)`` from rays on the patch grid."""
        plucker = compute_plucker_tokens(K.float(), c2w_norm.float(), 64, 64, self.patch_grid, device=device)
        return self.addr_embed(plucker.to(dtype))  # (B, T, ppf, H, d)

    def _encoder_address(self, c2w: Tensor, K: Tensor, device, dtype) -> Tensor:
        """Return the encoder address ``(B, T, K, H, pose_dim)`` from the pixel-rate ``(B, PT, ..)`` cameras.

        The full ray field is cast at ``plucker_in_res``, folded onto the content grid by the
        :class:`PluckerEncoder`, pooled to ``pool_K`` regions and projected per head.
        """
        self.plucker_enc.gradient_checkpointing = self.gradient_checkpointing
        grid = rearrange(self.plucker_enc(c2w, K), "b c t h w -> b t (h w) c")  # (B, T, ppf, dim)
        pooled = self._ckpt_tok(self.addr_pooler, grid)  # (B, T, K, dim)
        addr = self.addr_proj(pooled)  # (B, T, K, H*pose_dim)
        if self.addr_whiten_pre_bypass:
            self._addr_enc = rearrange(addr, "b t k (h d) -> b t k h d", h=self.num_heads)  # read in forward

        if self.plucker_tile_bypass:
            # The ray code of token k from the latent-rate owner cameras, in the origin_scale units of the
            # address.
            T = grid.shape[1]
            f = infer_fold(c2w.shape[1], T)
            code = tile_ray_code(
                c2w[:, ::f][:, :T],
                K[:, ::f][:, :T],
                self.patch_grid,
                self.pool_tiles,
                depths=tuple(d / self.cam_trans_scale for d in (4.0, 16.0)),
            )  # (B, T, K, 9)
            code = torch.cat([code[..., :3], code[..., 3:] / self.plucker_origin_scale], dim=-1)
            if self.plucker_tile_bypass_split:
                # Same Linear, its input masked per head: weight (H*pose_dim, 9) viewed as (H, pose_dim, 9).
                # code: (B, T, K, H, 9)
                code = code[..., None, :].to(addr.dtype) * self.tile_bypass_mask.to(addr.dtype)
                w = self.addr_tile_bypass.weight.view(self.num_heads, self.pose_dim, 9).to(addr.dtype)
                byp = torch.einsum("btkhi,hdi->btkhd", code, w).flatten(-2)
            else:
                byp = self.addr_tile_bypass(code.to(addr.dtype))
            addr = addr + self.plucker_tile_bypass_gain * byp

        if self.plucker_pose_bypass:
            # The conv branch does not preserve pose distances; a linear map of the frame-mean raw ray gives
            # the address a component where nearby poses stay nearby. Shared across the K regions.
            T = grid.shape[1]
            f = infer_fold(c2w.shape[1], T)
            plk_lat = compute_plucker_tokens(
                K[:, ::f][:, :T].float(), c2w[:, ::f][:, :T].float(), 64, 64, self.patch_grid, device=device
            )  # (B, T, gh*gw, 6)
            addr = addr + self.addr_bypass(plk_lat.mean(dim=2, keepdim=True).to(addr.dtype))

        return rearrange(addr, "b t k (h d) -> b t k h d", h=self.num_heads)

    def _tile_code(self, c2w_lat: Tensor, K_lat: Tensor) -> Tensor:
        """Return the tile ray code ``(B, T, K, 9)`` in address units.

        Layout ``[mean ray, (o + 4 d)/s, (o + 16 d)/s]``, the same code the ``tile_rays`` pose target uses;
        ``c2w_lat`` is already divided by ``cam_trans_scale``.
        """
        code = tile_ray_code(
            c2w_lat,
            K_lat,
            self.patch_grid,
            self.pool_tiles,
            depths=tuple(d / self.cam_trans_scale for d in (4.0, 16.0)),
        )
        return torch.cat([code[..., :3], code[..., 3:] / self.plucker_origin_scale], dim=-1)

    def _geo_address(self, c2w_lat: Tensor, K_lat: Tensor, dtype) -> Tensor:
        """Return the geometric address ``(B, T, K, H, pose_dim)``: a Linear of each tile's ray code."""
        addr = self.addr_geo_net(self._tile_code(c2w_lat, K_lat).to(dtype))
        return rearrange(addr, "b t k (h d) -> b t k h d", h=self.num_heads)

    def _scale_cams(self, c2w: Tensor) -> Tensor:
        """Divide the c2w translation column by ``cam_trans_scale`` (returns the input itself at 1.0)."""
        if self.cam_trans_scale == 1.0:
            return c2w

        c = c2w.float().clone()
        c[..., :3, 3] = c[..., :3, 3] / self.cam_trans_scale
        return c.to(c2w.dtype)

    def build_write_side(self, latents: Tensor, c2w: Tensor, K: Tensor):
        """Build the write side (addresses, content) for every content frame.

        The single source of the write side for :meth:`forward` and the coarse readers, and the one place
        the cameras are rescaled by ``cam_trans_scale``: the encoder ingests the pixel-rate rays, and the
        returned ``c2w_lat = c2w[:, ::f]`` (the owner camera of each latent frame under the causal temporal
        fold) is what the SE(3) warps, the seed and the detokenizer rays use.

        Args:
            latents: ``(B, T, C, H, W)`` content frames.
            c2w: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world (PT == T without a temporal fold).
            K: ``(B, PT, 3, 3)`` intrinsics.

        Returns:
            ``(addr, content, tpf, c2w_lat)``: ``addr`` ``(B, T, tpf, H, pose_dim)``, ``content``
            ``(B, T, tpf, dim)``, ``tpf`` tokens per frame (``ppf`` or ``pool_K``), ``c2w_lat`` ``(B, T, 4, 4)``.
        """
        device, dtype = latents.device, self.patch_embedding.weight.dtype
        B, T = latents.shape[:2]
        c2w = self._scale_cams(c2w)
        f = infer_fold(c2w.shape[1], T)
        c2w_lat, K_lat = c2w[:, ::f][:, :T], K[:, ::f][:, :T]
        if self.router_type == "footprint_grid":  # normalized intrinsics for the tile rays of route_cells
            self._route_K = K_lat[:, :1].float()

        if self.plucker_encoder:
            # Without the temporal fold the encoder gets the latent-rate owner cameras, so it still lands on
            # the content grid.
            cam = (c2w, K) if self.plucker_encoder_temporal_fold else (c2w_lat, K_lat)
            if self.addr_geo:
                addr = self._geo_address(c2w_lat, K_lat, dtype)  # (B, T, K, H, d)
            else:
                addr = self._encoder_address(*cam, device, dtype)  # (B, T, K, H, d)
                if self.addr_head_geo:
                    # Heads [0, H/2): geometric address; heads [H/2, H): the encoder address, the only part
                    # the trainer whitens (out["addr_whiten"] = self._addr_enc).
                    geo = self.addr_geo_net(self._tile_code(c2w_lat, K_lat).to(dtype))
                    geo = rearrange(geo, "b t k (h d) -> b t k h d", h=self.num_heads // 2)
                    self._addr_enc = addr[..., self.num_heads // 2 :, :]
                    addr = torch.cat([geo, self._addr_enc], dim=-2)
            content_tf = rearrange(self._content(latents), "b (t p) d -> b t p d", t=T)

            if self.plucker_value:
                plucker = compute_plucker_tokens(
                    K_lat.float(), c2w_lat.float(), 64, 64, self.patch_grid, device=device
                ).to(dtype)
                content_tf = content_tf + self._plucker_value_embed(plucker)

            content = self._ckpt_tok(self.pooler, content_tf)  # (B,T,K,dim)
            if self.pool_token_dropout:
                content = nested_prefix_mask(content, self.pool_mask, self.training, keep_k=self.eval_keep_k)

            return addr, content, self.pool_K, c2w_lat

        if self.pool_K is None:
            addr = self._address(c2w_lat, K_lat, device, dtype)  # (B, T, ppf, H, d)
            content = rearrange(self._content(latents), "b (t p) d -> b t p d", t=T)
            return addr, content, self.ppf, c2w_lat

        # Pooled path without the encoder: the frame-mean (or RayPooler) pose plus learned region codes.
        Kk = self.pool_K
        plucker = compute_plucker_tokens(
            K_lat.float(), c2w_lat.float(), 64, 64, self.patch_grid, device=device
        ).to(dtype)
        region_pose = (
            self.ray_pooler(plucker)
            if self.ray_addr
            else plucker.mean(dim=2, keepdim=True).expand(B, T, Kk, 6)
        )
        addr = self.addr_embed_pool(region_pose)  # (B, T, K, H, d)
        content_tf = rearrange(self._content(latents), "b (t p) d -> b t p d", t=T)
        if self.plucker_value:
            content_tf = content_tf + self._plucker_value_embed(plucker)

        content = self.pooler(content_tf)  # (B, T, K, dim)
        if self.pool_token_dropout:
            content = nested_prefix_mask(content, self.pool_mask, self.training, keep_k=self.eval_keep_k)

        return addr, content, Kk, c2w_lat

    def _plucker_value_embed(self, plucker: Tensor) -> Tensor:
        """Fourier-lift the per-patch plucker and project to ``dim``; added to the content before pooling."""
        if self.plucker_value_bands > 0:
            proj = plucker.unsqueeze(-1) * self.plucker_value_freqs.to(plucker.dtype)  # (..., 6, bands)
            plucker = torch.cat([plucker, proj.sin().flatten(-2), proj.cos().flatten(-2)], dim=-1)

        return self.plucker_value_net(plucker)

    def _detok_pose(self, addr_q: Tensor | None, n_q: int) -> Tensor | None:
        """Return the per-frame detokenizer pose vector ``(B, n_q, H*pose_dim)``.

        It is the mean of the frame's read addresses; None when ``detok_pose_cond`` is off.
        """
        if not self.detok_pose_cond:
            return None

        return rearrange(addr_q, "b (t p) h d -> b t p (h d)", t=n_q).mean(dim=2)

    def _detok_rays(self, c2w_sel: Tensor, K_sel: Tensor) -> Tensor | None:
        """Return per-patch target-ray features ``(B, n, ppf, 3 * (1 + 2 * bands))`` for the detokenizer.

        Fourier-lifted unit ray directions of the target cameras through the patch grid (the origin is per
        frame and already in the address). None when ``detok_ray_cond`` is off.
        """
        if not self.detok_ray_cond:
            return None

        plk = compute_plucker_tokens(
            K_sel.float(), c2w_sel.float(), 64, 64, self.patch_grid, device=c2w_sel.device
        )
        d = plk[..., 3:]  # (B, n, ppf, 3) unit ray direction
        proj = d.unsqueeze(-1) * self.detok_ray_freqs.to(d.dtype)
        return torch.cat([d, proj.sin().flatten(-2), proj.cos().flatten(-2)], dim=-1)

    def _detok_chunked(self, reads: Tensor, pose: Tensor | None, rays: Tensor | None) -> Tensor:
        """Run ``detok`` on ``reads`` ``(B, T, pool_K, dim)``, ``detok_ckpt_frames`` frames per checkpoint.

        The detokenizer decodes every frame on its own, so the output equals that of a single call. Under
        one checkpoint its backward holds the activations of all ``T * ppf`` patch queries at once; per
        chunk it holds those of one chunk. Only active in checkpointed training.
        """
        n = self.detok_ckpt_frames
        chunked = self.checkpoint_tokenizer and self.gradient_checkpointing and self.training
        if not chunked or n <= 0 or reads.shape[1] <= n:
            return self._ckpt_tok(self.detok, reads, pose, rays)

        outs = []
        for i in range(0, reads.shape[1], n):
            sl = slice(i, i + n)
            outs.append(
                self._ckpt_tok(
                    self.detok,
                    reads[:, sl],
                    None if pose is None else pose[:, sl],
                    None if rays is None else rays[:, sl],
                )
            )

        return torch.cat(outs, dim=1)

    def _readout(
        self, hidden: Tensor, n_q: int, pose: Tensor | None = None, rays: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Map the per-token GSA reads ``(B, n_q*tpf, dim)`` to latents ``(B, n_q, C, H, W)``.

        Un-pools through ``detok`` (conditioned on ``pose`` / ``rays`` when enabled), then applies the
        per-patch ``head`` and unpatchifies.

        Returns:
            ``(pred, conf)``; ``conf`` ``(B, n_q, H, W)`` is the per-pixel ``1 + exp(raw)`` or None.
        """
        if self.pool_K is not None:
            reads = rearrange(hidden, "b (t k) d -> b t k d", t=n_q)
            # (B, n_q*ppf, dim)
            hidden = rearrange(self._detok_chunked(reads, pose, rays), "b t p d -> b (t p) d")

        tokens = self.head(hidden)
        pred = self._unpatchify(tokens, n_q=n_q)
        return pred, (self._conf_map(hidden, n_q) if self.use_conf_head else None)

    def route_cells(self, c2w_lat: Tensor, tpf: int, layer_idx: int) -> Tensor | None:
        """Return the fixed write destinations ``(B, T * tpf, H)`` of the grid routers; None otherwise."""
        if self.router_type == "footprint_grid":
            # Token k goes to the slot hashing the voxel of its tile's footprint point, one depth per
            # (layer, head).
            assert tpf == self.pool_K, "footprint_grid routes tiles: tokens per frame must be pool_K"
            B, T = c2w_lat.shape[:2]
            # (B, T, K, 3) unit rays
            dirs = self._tile_code(c2w_lat, self._route_K.expand(B, T, 3, 3))[..., :3]
            o_metric = c2w_lat[..., :3, 3].float() * self.cam_trans_scale
            return footprint_route_cells(
                o_metric,
                dirs,
                layer_idx,
                self.num_heads,
                self.num_slots,
                cell_size=self.grid_cell_size,
                depths=tuple(self.footprint_route_depths),
            )
        if self.router_type != "grid":
            return None
        return grid_route_cells(
            c2w_lat,
            tpf,
            layer_idx,
            self.num_heads,
            self.num_slots,
            cell_size=self.grid_cell_size,
            yaw_bins=self.grid_yaw_bins,
            multires=self.grid_multires,
            token_hash=self.grid_token_hash,
            hash_mode=self.grid_hash,
        )

    def pose_write_tokens(self, c2w_lat: Tensor, tpf: int) -> Tensor | None:
        """Return the per-token writer pose codes ``(B, T*tpf, value_pose_channels)``; None when off."""
        if self.value_pose_channels == 0:
            return None

        return pose_code(c2w_lat, self.value_pose_channels).repeat_interleave(tpf, dim=1)

    def _seed(self, addr_q: Tensor, rep_read_tok: Tensor | None = None) -> Tensor:
        """Build the prediction-stream seed ``(B, S, dim)``.

        ``warped_const_seed``: a learned constant placed into the target camera frame by the SE(3) operator
        (``unwarp_output`` with ``rep_read_tok``), so the seed lives in the same warped frame as the reads.
        Otherwise the seed is the pose itself, ``q_seed(addr_q)``.
        """
        if self.warped_const_seed:
            h, d = self.num_heads, self.head_dim
            B, S = addr_q.shape[0], addr_q.shape[1]
            if self.seed_per_region:  # frame-major tokens: region of token s = s % pool_K
                seed = self.seed_emb.view(1, 1, self.pool_K, h, d).expand(B, S // self.pool_K, -1, h, d)
                seed = seed.reshape(B, S, h, d)
            else:
                seed = self.seed_emb.view(1, 1, h, d).expand(B, S, h, d)

            if rep_read_tok is not None:
                seed = unwarp_output(seed, rep_read_tok, self.seed_trans_coeff, self.gta_se3_dim)

            return self.q_seed(rearrange(seed, "b s h d -> b s (h d)"))

        return self.q_seed(rearrange(addr_q, "b s h d -> b s (h d)"))

    def forward(
        self,
        latents: Tensor,
        c2w_norm: Tensor,
        K: Tensor,
        target_frames: Tensor,
        initial_states: list[tuple[Tensor, Tensor]] | None = None,
        disable_writes: bool = False,
        also_writefree: bool = False,
        read_entropy_noise: float = 0.0,
        write_mask: Tensor | None = None,
        debug: dict | None = None,
    ) -> dict:
        """Predict, for each frame ``t``, the latents of ``target_frames[:, t]``.

        Args:
            latents: ``(B, T, C, H, W)`` latent frames.
            c2w_norm: ``(B, PT, 4, 4)`` frame-0-rebased camera-to-world.
            K: ``(B, PT, 3, 3)`` intrinsics.
            target_frames: ``(B, T)`` long; the frame each position queries for.
            initial_states: Per-layer ``(hk, hv)`` slot states to start from; ``None`` = zeros.
            disable_writes: Freeze the seeded states (no writes, no decay) and only read them.
            also_writefree: Also read every frame ``[1, T)`` at its own pose from the frozen full-clip
                memory and return it as ``pred_writefree`` (one forward call, so DDP static_graph holds).
                Must stay constant across steps.
            read_entropy_noise: Logit noise std for the write-free read-entropy term.
            write_mask: ``(B, T)`` bool; ``False`` frames are never written and never decay the store.
            debug: Diagnostics only. Records ``addr_k`` / ``addr_q`` / ``target_frames`` / ``tpf`` and a
                per-layer sub-dict filled by each :class:`SlotLayer`.

        Returns:
            ``pred`` ``(B, T, C, H, W)`` plus, when enabled, ``conf``, ``pred_writefree`` / ``conf_writefree``,
            ``pred_pool_recon``, the pose-decoder outputs (``addr_pose``, ``addr``, ``addr_whiten``,
            ``c2w_lat``) and ``read_entropy_per_layer``.
        """
        device = latents.device
        B, T = latents.shape[:2]
        H, d = self.num_heads, self.pose_dim  # addresses live on the pose block

        # addr (B, T, tpf, H, d) stays unflattened for the write-free own-pose read below.
        addr, content, tpf, c2w_lat = self.build_write_side(latents, c2w_norm, K)
        idx = target_frames[:, :, None, None, None].expand(B, T, tpf, H, d)
        addr_q = rearrange(torch.gather(addr, 1, idx), "b t p h d -> b (t p) h d")
        addr_k = rearrange(addr, "b t p h d -> b (t p) h d")
        if self.pool_recon_aux:  # memory-free reconstruction of the frame from its own write tokens
            # Training decodes a random frame subset: this decoder is not checkpointed, so a whole clip is
            # costly in memory.
            rec_frames = None
            if self.training and 0 < self.pool_recon_frames < T:
                rec_frames = torch.randperm(T, device=device)[: self.pool_recon_frames].sort().values
            rec_in = content if rec_frames is None else content[:, rec_frames]
            rec = rearrange(self.pool_recon_detok(rec_in), "b t p d -> b (t p) d")
            pool_recon = self._unpatchify(self.head(rec), n_q=rec_in.shape[1])
        content = rearrange(content, "b t p d -> b (t p) d")

        wm_tok = None
        if write_mask is not None:  # per token (B, T*tpf, 1, 1); False = never written
            assert write_mask.shape == (B, T), f"write_mask must be (B, T), got {tuple(write_mask.shape)}"
            wm_tok = write_mask.to(device).repeat_interleave(content.shape[1] // T, dim=1)[:, :, None, None]

        # Temporal RoPE: key by its write frame, query by its target frame (integer positions, so causal).
        if self.temporal_rope:
            tpf = content.shape[1] // T
            q_time = target_frames.repeat_interleave(tpf, dim=1)  # (B, S)
            k_time = torch.arange(T, device=device).repeat_interleave(tpf)[None].expand(B, -1)  # (B, S)
        else:
            q_time = k_time = None

        # GTA SE(3) matrices: inv(c2w) at the write frame canonicalizes the value / warps the write key; c2w
        # at the target frame re-poses the read output / transpose-warps the read query.
        if self.gta_value_warp or self.gta_qk_warp:
            tpf = content.shape[1] // T
            rep_w_frame, rep_r_frame = se3_value_reps(c2w_lat)  # (B, T, 4, 4)
            rep_write_tok = to_token_reps(rep_w_frame, tpf)
            rep_read_tok = to_token_reps(rep_r_frame, tpf, target_frames)
            rep_own_tok = to_token_reps(rep_r_frame, tpf) if self.hier_write else None  # own-pose un-warp
        else:
            rep_w_frame = rep_write_tok = rep_read_tok = rep_own_tok = None

        pose_write_tok = self.pose_write_tokens(c2w_lat, content.shape[1] // T)
        hidden = self._seed(addr_q, rep_read_tok)

        # Target-camera rays for the detokenizer: the latent-rate cameras gathered at the targets.
        f_lat = infer_fold(K.shape[1], T)
        K_lat = K[:, ::f_lat][:, :T]
        rays_tgt = self._detok_rays(
            torch.gather(c2w_lat, 1, target_frames[:, :, None, None].expand(B, T, 4, 4)),
            torch.gather(K_lat, 1, target_frames[:, :, None, None].expand(B, T, 3, 3)),
        )

        if debug is not None:
            debug["tpf"] = content.shape[1] // T
            debug["target_frames"] = target_frames.detach()
            debug["layers"] = {li: {} for li in range(self.num_layers)}
            debug["addr_k"] = addr_k.detach()
            debug["addr_q"] = addr_q.detach()

        # Active-write pass; with also_writefree each block also returns its final full-clip slot state.
        boundary_states: list | None = [] if also_writefree else None
        for li, blk in enumerate(self.blocks):
            init_li = initial_states[li] if initial_states is not None else None
            args = (
                hidden,
                content,
                addr_k,
                addr_q,
                q_time,
                k_time,
                init_li,
                disable_writes,
                also_writefree,
                rep_write_tok,
                rep_read_tok,
                rep_own_tok,
                content.shape[1] // T,  # tpf
                debug["layers"][li] if debug is not None else None,
                self.route_cells(c2w_lat, content.shape[1] // T, li),
                wm_tok,
                pose_write_tok,
            )

            if self.gradient_checkpointing and self.training:
                ret = checkpoint(blk, *args, use_reentrant=False)
            else:
                ret = blk(*args)

            # hier_write appends the evolved content; also_writefree appends the final slot state.
            if blk.hier_write and also_writefree:
                hidden, content, fstate = ret
                boundary_states.append(fstate)
            elif blk.hier_write:
                hidden, content = ret
            elif also_writefree:
                hidden, fstate = ret
                boundary_states.append(fstate)
            else:
                hidden = ret

        pred, conf = self._readout(hidden, n_q=T, pose=self._detok_pose(addr_q, T), rays=rays_tgt)
        out = {"pred": pred}
        if conf is not None:
            out["conf"] = conf
        if self.pool_recon_aux:
            out["pred_pool_recon"] = pool_recon  # (B, T, C, H, W) from the write tokens alone
            if rec_frames is not None:  # (n,) the frames decoded; pred_pool_recon is then (B, n, C, H, W)
                out["pool_recon_frames"] = rec_frames

        if self.use_pose_decoder and addr is not None:
            # Decoded inside forward: under DDP static_graph, parameters used outside it never get their
            # gradients synced. Autocast is off to keep the fp32 decoder and the trainer's covariance term
            # at full precision.
            with torch.autocast("cuda", enabled=False):
                out["addr_pose"] = self.pose_decoder(addr)  # (B, T, tpf, H, n_poses, 9)

            out["addr"] = addr  # (B, T, tpf, H, pose_dim)
            if self.addr_whiten_pre_bypass or self.addr_head_geo:
                out["addr_whiten"] = self._addr_enc  # the encoder part, for the trainer's var/cov terms
            # Metric owner cameras (the trainer's revisit gate is in world units), not the scaled c2w_lat.
            out["c2w_lat"] = c2w_norm[:, ::f_lat][:, :T]

        if also_writefree:
            # Read every frame [1, T) at its own pose from the frozen full-clip memory (s = g = 0): an oracle
            # read that includes the target's own write, unlike the causal boundary read of the coarse readers.
            tpf = content.shape[1] // T
            read_idx = torch.arange(1, T, device=device)
            n_read = int(read_idx.numel())
            q_time_wf = read_idx.repeat_interleave(tpf)[None].expand(B, -1) if self.temporal_rope else None
            # The store holds canonicalized values and warped keys: re-pose the output into each read frame.
            rep_read_wf = (
                to_token_reps(rep_r_frame[:, read_idx], tpf)
                if (self.gta_value_warp or self.gta_qk_warp)
                else None
            )

            addr_q_wf = rearrange(addr[:, read_idx], "b r p h d -> b (r p) h d")  # own-pose read query
            hidden_wf = self._seed(addr_q_wf, rep_read_wf)

            read_ents: list[Tensor] = []  # per-layer (H,) read entropy
            for li, blk in enumerate(self.blocks):
                # Computed before the read: under query_cond the entropy must see the hidden state the query
                # is built from.
                if self.compute_read_entropy and self.training:
                    ent_h, _ = blk.read_entropy(
                        addr_q_wf,
                        boundary_states[li][0],
                        rep_read_wf,
                        noise_std=read_entropy_noise,
                        hidden=hidden_wf,
                    )
                    read_ents.append(ent_h)

                wf_args = (hidden_wf, addr_q_wf, q_time_wf, boundary_states[li])
                if self.gradient_checkpointing and self.training:
                    hidden_wf = checkpoint(
                        lambda *a, _b=blk: _b.read_from_state(
                            *a, use_chunk=True, rep_read_tok=rep_read_wf, tpf=tpf
                        ),
                        *wf_args,
                        use_reentrant=False,
                    )
                else:
                    hidden_wf = blk.read_from_state(
                        *wf_args, use_chunk=True, rep_read_tok=rep_read_wf, tpf=tpf
                    )

            coarse_gen, conf_wf = self._readout(
                hidden_wf,
                n_q=n_read,
                pose=self._detok_pose(addr_q_wf, n_read),
                rays=self._detok_rays(c2w_lat[:, read_idx], K_lat[:, read_idx]),
            )  # frames [1, T)
            out["pred_writefree"] = torch.cat([latents[:, 0:1].to(coarse_gen.dtype), coarse_gen], dim=1)
            if conf_wf is not None:  # frame 0 is the ground-truth copy, so its confidence is 1
                out["conf_writefree"] = torch.cat([torch.ones_like(conf_wf[:, :1]), conf_wf], dim=1)
            if read_ents:
                out["read_entropy_per_layer"] = torch.stack(read_ents)  # (L, H) nats

        return out
