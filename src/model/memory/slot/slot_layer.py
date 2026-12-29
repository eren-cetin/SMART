"""One geometry-addressed Gated-Slot-Attention layer of :class:`SlotMemory`.

Writes ``(key = frame address, value = content)`` into a routed, decayed slot store (the ``fla`` GSA kernel)
and reads it with the target address into the prediction stream. The prediction stream never feeds the
keys, values or routing, so the store stays a clean geometry-to-content memory.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from fla.modules import GatedMLP, RMSNorm
from fla.ops.gsa import chunk_gsa, fused_recurrent_gsa

try:
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None

from torch import Tensor, nn

from src.model.embeddings.gta import scale_mask, unwarp_output, warp_key_or_value, warp_query
from src.model.embeddings.rope import RoPE1D, _apply_cam_blockdiag


def _se3_first_order(xi: Tensor) -> Tensor:
    """Return the first-order SE(3) exponential ``(..., 4, 4)`` of a ``(..., 6)`` tangent.

    The tangent is (axis-angle, translation); ``M = I + hat(xi)``, valid for small ``|xi|``. The bottom
    row stays ``[0, 0, 0, 1]``.
    """
    omega, trans = xi[..., :3], xi[..., 3:]
    lead = xi.shape[:-1]
    M = torch.eye(4, device=xi.device, dtype=xi.dtype).expand(*lead, 4, 4).clone()
    wx, wy, wz = omega.unbind(-1)
    z = torch.zeros_like(wx)
    skew = torch.stack([z, -wz, wy, wz, z, -wx, -wy, wx, z], dim=-1).reshape(*lead, 3, 3)
    M[..., :3, :3] = M[..., :3, :3] + skew
    M[..., :3, 3] = trans
    return M


class SlotLayer(nn.Module):
    """One geometry-addressed GSA layer: route and write the content by pose, read the target by pose.

    The constructor arguments are the model config keys of the same name (see ``memory/hparams.py``);
    ``ppf`` is the tokens per frame and ``head_dim`` defaults to ``dim // num_heads``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_slots: int,
        topk: int,
        gate_logit_normalizer: float = 8.0,
        decay_type: str = "Mamba2",
        add_gumbel_noise: bool = True,
        router_score: str = "sigmoid",
        ffn_dim: int | None = None,
        norm_eps: float = 1e-5,
        v_silu: bool = True,
        decouple_write_gate: bool = False,
        ppf: int = 16,
        factored_slots: bool = False,
        decay_floor: float | None = None,
        qk_proj_mode: str = "none",
        temporal_rope_dim: int = 0,
        head_dim: int | None = None,
        router_hidden: int | None = None,
        router_type: str = "lin",
        read_scale_mult: float = 1.0,
        read_cosine: bool = False,
        read_cosine_scale: float | None = None,
        read_learnable_temp: bool = False,
        read_temp_clamp: bool = True,
        read_act_center: bool = False,
        gta_value_warp: bool = False,
        gta_qk_warp: bool = False,
        gta_se3_dim: int = 0,
        gta_trans_coeff_init: float = 0.01,
        read_pose_attn: bool = False,
        read_pose_prope: bool = False,
        hier_write: bool = False,
        query_cond: bool = False,
        content_key_dim: int = 0,
        write_key: str = "pose",
        router_topk_on_logits: bool = False,
        router_weight_norm: bool = True,
        router_score_fp32: bool = False,
        value_pose_channels: int = 0,
        read_pose_exact: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_slots = int(num_slots)
        self.topk = int(topk)
        self.head_dim = int(head_dim) if head_dim is not None else (self.dim // self.num_heads)
        self.inner = self.num_heads * self.head_dim  # GSA q/k/v width

        # Blocked keys: a leading SE(3)-warped content block plus the pose block, normed separately so the
        # content cannot dilute the pose self-match. Addresses live on the pose block.
        self.content_key_dim = int(content_key_dim)
        self.pose_dim = self.head_dim - self.content_key_dim
        if self.content_key_dim > 0:
            assert 0 < self.content_key_dim < self.head_dim and self.content_key_dim % 4 == 0, (
                f"content_key_dim {self.content_key_dim} must be % 4 == 0 and < head_dim {self.head_dim}"
            )
            self.ck_proj = nn.Linear(self.dim, self.num_heads * self.content_key_dim, bias=False)
            self.qc_proj = nn.Linear(self.dim, self.num_heads * self.content_key_dim, bias=False)
            self.ck_k_norm = RMSNorm(self.content_key_dim, eps=norm_eps)
            # zero-init: content score starts off
            self.ck_q_norm = RMSNorm(self.content_key_dim, eps=norm_eps)

        # Write-key variants: the read query stays the pose address, only the key and the router input change.
        self._write_key = str(write_key)
        assert self._write_key in ("pose", "mixed", "content"), self._write_key
        self._write_content_dim = {"pose": 0, "mixed": self.head_dim // 2, "content": self.head_dim}[
            self._write_key
        ]
        if self._write_content_dim > 0:
            assert self.content_key_dim == 0, "write_key and content_key_dim are alternative content keys"
            assert self.head_dim % 2 == 0, f"write_key needs an even head_dim, got {self.head_dim}"
            assert qk_proj_mode in ("none", "untied"), "write_key needs a read metric separate from the key"
            self.wk_proj = nn.Linear(self.dim, self.num_heads * self._write_content_dim, bias=False)
            self.wk_norm = RMSNorm(self._write_content_dim, eps=norm_eps)

        # Read temperature: self.scale is the fixed kernel base; read_learnable_temp folds a per-head
        # correction into q instead.
        self.read_cosine = bool(read_cosine)
        self.read_act_center = bool(read_act_center)
        self.read_learnable_temp = bool(read_learnable_temp)
        self.read_temp_clamp = bool(read_temp_clamp)
        base = (
            (float(read_cosine_scale) if read_cosine_scale else self.head_dim**0.5)
            if self.read_cosine
            else self.head_dim**-0.5
        )
        init_mult = 1.0 if self.read_cosine else float(read_scale_mult)  # cosine ignores read_scale_mult
        self.scale = init_mult * base
        if self.read_learnable_temp:
            # Log-space delta from init: bf16 resolves updates near 0, while an absolute log-temperature
            # would not move.
            self.log_read_temp = nn.Parameter(torch.zeros(self.num_heads))
            self.log_read_temp._no_weight_decay = True

        assert not (self.read_cosine and gta_qk_warp), (
            "read_cosine + gta_qk_warp unsupported (warp breaks unit q/k)"
        )
        self.temporal_rope_dim = int(temporal_rope_dim)  # 0 = off; else the leading q/k channels rotate

        # GTA: canonicalize the leading gta_se3_dim value channels at write and re-pose the read output;
        # gta_qk_warp does the same on the score side (write key, read query). See gta.py.
        self.gta_value_warp = bool(gta_value_warp)
        self.gta_qk_warp = bool(gta_qk_warp)
        self.gta_se3_dim = int(gta_se3_dim)
        if self.gta_value_warp or self.gta_qk_warp:
            assert self.gta_se3_dim > 0 and self.gta_se3_dim % 4 == 0 and self.gta_se3_dim <= self.head_dim, (
                f"gta_se3_dim={self.gta_se3_dim} must be in (0, head_dim={self.head_dim}] and % 4 == 0"
            )
            self.trans_coeff = nn.Parameter(torch.tensor(float(gta_trans_coeff_init)))
            self.trans_coeff._no_weight_decay = True

        # Both rotate the leading q/k channels; superimposed they would interfere.
        if self.gta_qk_warp:
            assert self.temporal_rope_dim == 0, (
                "gta_qk_warp and temporal_rope both rotate leading q/k channels; give them disjoint "
                "blocks before enabling together (ReRoPE Double-RoPE interference)."
            )

        if self.temporal_rope_dim > 0:
            self.rope1d = RoPE1D(self.temporal_rope_dim)

        self.add_gumbel_noise = bool(add_gumbel_noise)
        self.router_score = str(router_score)
        self.router_topk_on_logits = bool(router_topk_on_logits)
        self.router_weight_norm = bool(router_weight_norm)
        self.router_score_fp32 = bool(router_score_fp32)
        self.v_silu = bool(v_silu)
        self.decouple_write_gate = bool(decouple_write_gate)
        self.ppf = int(ppf)
        self.factored_slots = bool(factored_slots)
        self.decay_floor = float(decay_floor) if decay_floor is not None else None
        self.qk_proj_mode = str(qk_proj_mode)
        assert self.qk_proj_mode in ("none", "tied", "untied", "full_untied"), self.qk_proj_mode

        # Learned read metric on the address (read key/query only, not the router), without weight decay.
        # "tied" keeps the pose self-match (addr_q == addr_k gives q == k); "untied" drops that guarantee.
        def _eye_metric() -> nn.Parameter:
            p = nn.Parameter(torch.zeros(self.num_heads, self.pose_dim, self.pose_dim))
            p._no_weight_decay = True
            return p

        if self.qk_proj_mode == "tied":
            self.qk_proj = _eye_metric()
        elif self.qk_proj_mode == "untied":
            self.q_proj = _eye_metric()
            if self._write_key != "content":  # a content key never reads the address
                self.k_proj = _eye_metric()
        elif self.qk_proj_mode == "full_untied":  # a Linear on the flattened address: cross-head mixing
            _fw = self.num_heads * self.pose_dim
            self.q_full = nn.Linear(_fw, _fw, bias=False)
            self.k_full = nn.Linear(_fw, _fw, bias=False)
            self.q_full.weight._no_weight_decay = True
            self.k_full.weight._no_weight_decay = True

        if self.factored_slots:
            assert self.num_slots % self.ppf == 0, (
                f"factored_slots needs num_slots {num_slots} % ppf {ppf} == 0"
            )
            assert self.topk <= self.num_slots // self.ppf, (
                f"factored_slots: topk {self.topk} must be <= slots-per-patch {self.num_slots // self.ppf}"
            )

        self.v_proj = nn.Linear(self.dim, self.inner, bias=False)

        # Decoupled write gate: a learned per-(token, head) write magnitude instead of 1 - exp(decay).
        if self.decouple_write_gate:
            self.s_proj = nn.Linear(self.dim, self.num_heads, bias=True)

        # Geometry router from the flattened frame address to H*M logits: a Linear, or a 2-layer MLP with
        # router_hidden.
        _rout = self.num_heads * self.num_slots
        self.router_type = str(router_type)
        assert self.router_type in ("lin", "grid", "footprint_grid"), self.router_type
        if self.router_type in ("grid", "footprint_grid"):
            # The destination is a fixed pose-grid cell from the model; only the write amplitude is learned.
            self.r_amp = nn.Linear(self.inner, self.num_heads, bias=True)
        elif router_hidden:
            self.r_proj = nn.Sequential(
                nn.Linear(self.inner, int(router_hidden), bias=False),
                nn.SiLU(),
                nn.Linear(int(router_hidden), _rout, bias=False),
            )
        else:
            self.r_proj = nn.Linear(self.inner, _rout, bias=False)

        self.score_fn = (
            (lambda x: torch.sigmoid(x))
            if self.router_score == "sigmoid"
            else (lambda x: torch.softmax(x, dim=-1))
        )

        # Decay: "Mamba2" = one log-decay per head (g = -A dt); "GLA" = one per (head, slot) from f_proj.
        # Both are route-gated in _slot_gates, so off-route slots never decay.
        self.decay_type = str(decay_type)
        self.gate_logit_normalizer = float(gate_logit_normalizer)
        if self.decay_type == "Mamba2":
            self.a_proj = nn.Linear(self.dim, self.num_heads, bias=False)
            A = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16)
            self.A_log = nn.Parameter(torch.log(A))
            self.A_log._no_weight_decay = True
            dt_min, dt_max, dt_init_floor = 1e-3, 0.1, 1e-4
            log_dt = torch.rand(self.num_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
            dt = torch.exp(log_dt)
            dt = torch.clamp(dt, min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            self.dt_bias._no_weight_decay = True
        elif self.decay_type == "GLA":
            self.f_proj = nn.Linear(self.dim, self.num_heads * self.num_slots, bias=False)
        else:
            raise ValueError(f"decay_type must be 'Mamba2' or 'GLA', got {self.decay_type!r}")

        # Address norms on the pose block.
        self.q_norm = RMSNorm(self.pose_dim, eps=norm_eps)
        if self._write_key != "content":
            self.k_norm = RMSNorm(self.pose_dim, eps=norm_eps)

        # Read output and the residual MLP of the prediction stream.
        self.g_norm = RMSNorm(self.inner, eps=norm_eps)
        self.o_proj = nn.Linear(self.inner, self.dim, bias=False)
        self.mlp_norm = RMSNorm(self.dim, eps=norm_eps)
        interm = int(ffn_dim) if ffn_dim else 4 * self.dim
        self.mlp = GatedMLP(hidden_size=self.dim, intermediate_size=interm, hidden_act="swish")

        # Within-frame cross-attn over the read tokens (Q = prediction stream, KV = retrieved); xattn_o is
        # zero-init so it starts as a no-op.
        self.read_pose_attn = bool(read_pose_attn)
        self.read_pose_prope = bool(read_pose_prope) and self.read_pose_attn
        if self.read_pose_attn:
            self.xattn_heads = max(1, self.dim // 128)
            self.xattn_norm = RMSNorm(self.dim, eps=norm_eps)
            self.xattn_q = nn.Linear(self.dim, self.dim, bias=False)
            self.xattn_k = nn.Linear(self.dim, self.dim, bias=False)
            self.xattn_v = nn.Linear(self.dim, self.dim, bias=False)
            self.xattn_o = nn.Linear(self.dim, self.dim, bias=False)

        # value_pose_channels: the trailing value channels of every head carry the writer's pose code
        # [t, R col0, R col1, 1, 0..], so a read returns the mass-weighted mean camera of what it retrieved.
        # read_pose_exact applies that camera as full PRoPE in the read-pose cross-attention instead of the
        # camera predicted by cam_mlp.
        self.value_pose_channels = int(value_pose_channels)
        self.read_pose_exact = bool(read_pose_exact)
        if self.value_pose_channels > 0:
            assert 10 <= self.value_pose_channels <= self.head_dim - self.gta_se3_dim, (
                f"value_pose_channels {self.value_pose_channels} must fit after the {self.gta_se3_dim} warped channels"
            )
        if self.read_pose_exact:
            assert self.read_pose_prope and self.value_pose_channels > 0 and hasattr(self, "trans_coeff"), (
                "read_pose_exact needs read_pose_attn + read_pose_prope, value_pose_channels > 0 and a GTA warp"
            )

        if self.read_pose_prope:
            self.xattn_cam_dim = (self.dim // self.xattn_heads) // 2
        if self.read_pose_prope and not self.read_pose_exact:
            # A per-token camera recovered from the read output; cam_mlp zero-init = identity camera.
            self.cam_mlp = nn.Sequential(nn.Linear(self.head_dim, 64), nn.SiLU(), nn.Linear(64, 6))
            self.cam_scale = nn.Parameter(torch.tensor(0.1))
            self.cam_scale._no_weight_decay = True

        # Hierarchical write stream (asserted off in SlotMemory): an own-pose read folded into the next
        # layer's content; c_proj zero-init.
        self.hier_write = bool(hier_write)
        if self.hier_write:
            self.c_norm = RMSNorm(self.inner, eps=norm_eps)
            self.c_proj = nn.Linear(self.inner, self.dim, bias=False)

        # Hidden-conditioned read queries (asserted off in SlotMemory): zero-init delta on the read address.
        self.query_cond = bool(query_cond)
        if self.query_cond:
            self.qh_proj = nn.Linear(self.dim, self.num_heads * self.pose_dim, bias=False)

    def _apply(self, fn, recurse: bool = True):
        # Keep the _no_weight_decay params fp32 after .to(bf16); getattr because deepcopy (EMA) drops the
        # flag.
        ret = super()._apply(fn, recurse=recurse)
        with torch.no_grad():
            for p in self.parameters(recurse=True):
                p_is_not_fp32 = p.is_floating_point() and p.dtype != torch.float32
                if getattr(p, "_no_weight_decay", False) and p_is_not_fp32:
                    p.data = p.data.float()

        return ret

    def router_logits_from_input(self, addr_k_flat: Tensor) -> Tensor:
        """Return the raw per-(head, slot) router logits ``(..., H, M)``."""
        if self.router_type in ("grid", "footprint_grid"):
            raise RuntimeError("router_type=grid has no logits: the destination is a pose-grid cell")
        return rearrange(self.r_proj(addr_k_flat), "... (h m) -> ... h m", m=self.num_slots)

    def _route_grid(self, addr_k_flat: Tensor, route_cells: Tensor, debug: dict | None = None) -> Tensor:
        """Route to the given pose-grid cell: a one-hot scaled by the learned write amplitude.

        Same output and debug keys as the linear router, so downstream sees an ordinary top-1 multi-hot.
        """
        assert route_cells is not None, "router_type=grid needs route_cells (B, S, H) from the model"
        amp = torch.sigmoid(self.r_amp(addr_k_flat).float())  # (B, S, H) write amplitude in (0, 1)
        idx = route_cells.unsqueeze(-1)  # (B, S, H, 1)
        shape = (*route_cells.shape, self.num_slots)
        out = torch.zeros(shape, device=addr_k_flat.device, dtype=addr_k_flat.dtype)
        out = out.scatter_(-1, idx, amp.unsqueeze(-1).to(out.dtype))
        if debug is not None:
            debug["router_logits"] = torch.zeros(shape, device=out.device).scatter_(-1, idx, 10.0)
            debug["topk_idx"] = idx.detach()
            debug["topk_w"] = amp.unsqueeze(-1).detach()
            debug["s_multihot"] = out.detach()
        return out

    def _route(
        self, addr_k_flat: Tensor, debug: dict | None = None, route_cells: Tensor | None = None
    ) -> Tensor:
        """Return the top-k routing weights ``(B, S, H, M)`` of the geometry router on the frame address.

        With ``factored_slots`` token ``i`` may route only within the block of ``M // ppf`` slots of patch
        ``i % ppf``. ``route_cells`` ``(B, S, H)`` are the fixed destinations under ``router_type=grid``.
        ``debug`` records ``router_logits`` (fp32, pre-Gumbel) and the selection of :meth:`_topk_select`.
        """
        if self.router_type in ("grid", "footprint_grid"):
            return self._route_grid(addr_k_flat, route_cells, debug=debug)
        router = self.router_logits_from_input(addr_k_flat)

        if self.factored_slots:
            S = router.shape[-3]
            mp = self.num_slots // self.ppf
            patch = torch.arange(S, device=router.device) % self.ppf  # (S,)
            block = torch.arange(self.num_slots, device=router.device) // mp  # (M,)
            allowed = block[None, :] == patch[:, None]  # (S, M)
            router = router.masked_fill(~allowed[None, :, None, :], float("-inf"))

        if debug is not None:
            debug["router_logits"] = router.detach().float()

        if self.add_gumbel_noise and self.training:
            router = router - torch.empty_like(router).exponential_().log()

        if debug is not None:
            debug["noisy_router_logits"] = router.detach().float()

        return self._topk_select(router, debug=debug)

    def _topk_select(self, router: Tensor, debug: dict | None = None) -> Tensor:
        """Score, top-k and weight-normalize the router logits into multi-hot weights ``(B, S, H, M)``.

        ``router_topk_on_logits``: rank by the raw fp32 logits (no ties from bf16 sigmoid saturation).
        ``router_score_fp32``: score in fp32 so the weight, the only gradient path of ``r_proj``, keeps a
        nonzero derivative at large logits. ``router_weight_norm``: weights sum to 1 per token.
        """
        if self.router_topk_on_logits:
            idx = router.float().topk(self.topk, dim=-1).indices
        else:
            idx = self.score_fn(router).topk(self.topk, dim=-1).indices

        scored = self.score_fn(router.float() if self.router_score_fp32 else router)
        w = torch.gather(scored, dim=-1, index=idx)
        if self.router_score == "sigmoid" and self.router_weight_norm:
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-9)

        out = torch.zeros_like(router).scatter_(-1, idx, w.to(router.dtype))
        if debug is not None:
            debug["topk_idx"] = idx.detach()
            debug["topk_w"] = w.detach()
            debug["s_multihot"] = out.detach()

        return out

    def _decay(self, content: Tensor) -> Tensor:
        """Return the per-token log-decay computed from the content stream.

        ``decay_type="Mamba2"``: ``-exp(A_log) * softplus(a_proj(content) + dt_bias)``, shape
        ``(B, S, H, 1)``. ``decay_type="GLA"``: ``logsigmoid(f_proj(content)) / gate_logit_normalizer``,
        shape ``(B, S, H, M)``. ``decay_floor`` clamps the log-decay so the gate ``1 - exp(g)`` cannot
        saturate.
        """
        if self.decay_type == "GLA":
            f = rearrange(self.f_proj(content).float(), "b s (h m) -> b s h m", m=self.num_slots)
            g = F.logsigmoid(f) / self.gate_logit_normalizer  # (B, S, H, M)
        else:
            g = (
                -self.A_log.float().exp() * F.softplus(self.a_proj(content).float() + self.dt_bias)
            ).unsqueeze(-1)
        if self.decay_floor is not None:
            g = g.clamp(min=self.decay_floor)

        return g

    def _slot_gates(
        self, content: Tensor, s_multihot: Tensor, debug: dict | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return the GSA write gate ``s`` and log-decay ``g`` ``(B, S, H, M)`` from routing and content.

        Default: ``g = decay * route_weight`` and ``s = 1 - exp(g)``, a leaky integrator whose write rate is
        ``~|decay| * route_weight``. ``decouple_write_gate``: a learned gate sets how much to write while
        ``g`` keeps the same decay, so a slot can stay durable without writing weakly. ``debug`` records
        ``decay``, ``g`` and ``s`` in their native dtype.
        """
        decay = self._decay(content)  # (B, S, H, 1) per head, or (B, S, H, M) under GLA
        g = decay * s_multihot  # (B, S, H, M)

        if self.decouple_write_gate:
            write = torch.sigmoid(self.s_proj(content)).unsqueeze(-1)  # (B, S, H, 1)
            s = write * s_multihot
        else:
            s = 1 - g.exp()

        if debug is not None:
            debug["decay"] = decay.detach()
            debug["g"] = g.detach()
            debug["s"] = s.detach()

        return s, g

    def _read_addr(self, addr: Tensor, which: str) -> Tensor:
        """Apply the learned read metric (``qk_proj_mode``) to a read address ``(B, S, H, pose_dim)``.

        ``which`` (``"q"`` / ``"k"``) picks the side; the router always sees the raw address.
        """
        if self.qk_proj_mode == "none":
            return addr

        if self.qk_proj_mode == "full_untied":
            lin = self.q_full if which == "q" else self.k_full
            flat = rearrange(addr, "b s h d -> b s (h d)")
            out = flat @ lin.weight.to(addr.dtype).T
            return rearrange(out, "b s (h d) -> b s h d", h=self.num_heads)

        if self.qk_proj_mode == "tied":
            w = self.qk_proj
        else:
            w = self.q_proj if which == "q" else self.k_proj

        return torch.einsum("bshd,hde->bshe", addr, w.to(addr.dtype))

    def _read_act(self, x: Tensor) -> Tensor:
        """Activate the GSA read q/k: L2-normalize per head (``read_cosine``) or SiLU.

        ``read_act_center`` subtracts the per-vector mean after the SiLU: the nonzero mean of SiLU on a
        normed input puts part of every vector's energy in one shared direction, which biases the slot
        score towards occupied slots.
        """
        if self.read_cosine:
            return F.normalize(x, dim=-1)

        s = F.silu(x)
        return s - s.mean(-1, keepdim=True) if self.read_act_center else s

    def _apply_read_temp(self, q: Tensor) -> Tensor:
        """Scale the read query by the learned per-head temperature ``exp(log_read_temp)``.

        Clamped to [0.25, 8] unless ``read_temp_clamp`` is off.
        """
        if not self.read_learnable_temp:
            return q

        log_t = self.log_read_temp.float()
        if self.read_temp_clamp:
            log_t = log_t.clamp(math.log(0.25), math.log(8.0))

        f = log_t.exp().to(q.dtype)
        return q * f.view(1, 1, -1, 1)

    def _cond_query(self, addr_q: Tensor, hidden: Tensor | None) -> Tensor:
        """Add the hidden-conditioned zero-init delta to the read-query address (identity if off)."""
        if not self.query_cond or hidden is None:
            return addr_q

        return addr_q + rearrange(self.qh_proj(hidden), "b s (h d) -> b s h d", h=self.num_heads)

    def _ablated_write_key(self, addr_k: Tensor, content: Tensor | None) -> tuple[Tensor, Tensor]:
        """Return the unwarped write key and router input under ``write_key`` "mixed" / "content".

        "mixed" is ``[content | trailing half of the pose key]``, "content" the content alone; ``content=None``
        (diagnostics) zeroes the content block.
        """
        d = self._write_content_dim
        if content is None:
            ck = ck_block = addr_k.new_zeros(*addr_k.shape[:-1], d)
        else:
            ck = rearrange(self.wk_proj(content), "b s (h d) -> b s h d", h=self.num_heads)
            ck_block = self.wk_norm(ck)

        if self._write_key == "content":
            return self._read_act(ck_block), rearrange(ck, "b s h d -> b s (h d)")

        k_pose = self.k_norm(self._read_addr(addr_k, "k"))[..., d:]
        k = self._read_act(torch.cat([ck_block, k_pose], dim=-1))
        return k, rearrange(torch.cat([ck, addr_k[..., d:]], dim=-1), "b s h d -> b s (h d)")

    def _build_write_key(self, addr_k: Tensor, content: Tensor | None, rep_write_tok: Tensor | None):
        """Return the write key ``[canonical content | pose]`` ``(B, S, H, head_dim)`` and the router input.

        The content block is SE(3)-canonicalized at write; ``content=None`` (diagnostics) zeroes it. With
        ``content_key_dim == 0`` this is the plain pose key.
        """
        if self._write_key != "pose":
            return self._ablated_write_key(addr_k, content)

        k_pose = self.k_norm(self._read_addr(addr_k, "k"))
        if self.content_key_dim == 0:
            return self._read_act(k_pose), rearrange(addr_k, "b s h d -> b s (h d)")

        if content is None:
            ck = ck_block = k_pose.new_zeros(*k_pose.shape[:-1], self.content_key_dim)
        else:
            ck = rearrange(self.ck_proj(content), "b s (h d) -> b s h d", h=self.num_heads)
            if rep_write_tok is not None:
                ck = warp_key_or_value(ck, rep_write_tok, self.trans_coeff, self.content_key_dim)

            ck_block = self.ck_k_norm(ck)

        k = self._read_act(torch.cat([ck_block, k_pose], dim=-1))
        # The router sees the raw blocked key, so co-visible views route together by pose and content.
        router_in = rearrange(torch.cat([ck, addr_k], dim=-1), "b s h d -> b s (h d)")
        return k, router_in

    def _build_read_query(self, addr_q: Tensor, hidden: Tensor | None, rep_read_tok: Tensor | None) -> Tensor:
        """Return the read query ``[target-warped qc_proj(hidden) | pose]``.

        The content block is gated by the zero-init ``ck_q_norm`` and transpose-warped by the target camera;
        ``hidden=None`` (diagnostics) zeroes it. With ``content_key_dim == 0`` this is the plain pose query.
        """
        q_pose = self.q_norm(self._read_addr(self._cond_query(addr_q, hidden), "q"))
        if self.content_key_dim == 0:
            return self._read_act(q_pose)

        if hidden is None:
            qc = q_pose.new_zeros(*q_pose.shape[:-1], self.content_key_dim)
        else:
            qc = rearrange(self.qc_proj(hidden), "b s (h d) -> b s h d", h=self.num_heads)
            if rep_read_tok is not None:
                qc = warp_query(qc, rep_read_tok, self.trans_coeff, self.content_key_dim)

            qc = self.ck_q_norm(qc)

        return self._read_act(torch.cat([qc, q_pose], dim=-1))

    def _read_slot_scores(self, q: Tensor, hk: Tensor) -> Tensor:
        """Return the slot read scores ``scale * q @ hk`` ``(B, S, H, M)`` in fp32.

        The GSA kernel computes the same score internally but does not expose it.
        """
        return self.scale * torch.einsum("bshd,bhdm->bshm", q.float(), hk.float())

    def read_entropy(
        self,
        addr_q: Tensor,
        hk: Tensor,
        rep_read_tok: Tensor | None = None,
        noise_std: float = 0.0,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return the per-head ``(H,)`` and union read entropy (nats) against a frozen key state ``hk``.

        The entropy is that of the softmax over slots. A head near ``log(M)`` reads uniformly;
        ``exp(union)`` counts the distinct slots gathered across heads. ``noise_std`` adds logit noise
        before the softmax so a collapsed uniform read, an entropy maximum with zero gradient, is not a
        fixed point of an entropy penalty. Same query as :meth:`read_from_state` without the temporal RoPE.
        """
        q = self._build_read_query(addr_q, hidden, rep_read_tok)
        if self.gta_qk_warp and rep_read_tok is not None:
            q = warp_query(q, rep_read_tok, self.trans_coeff, self.gta_se3_dim)

        q = self._apply_read_temp(q)

        score = self._read_slot_scores(q, hk)  # (B, S, H, M) fp32
        if noise_std > 0.0:
            score = score + noise_std * torch.randn_like(score)

        p = score.softmax(dim=-1)  # (B, S, H, M)
        logp = score.log_softmax(dim=-1)
        ent_per_head = -(p * logp).sum(-1).mean(dim=(0, 1))  # (H,)
        p_union = p.mean(dim=2)  # (B, S, M)
        union_ent = -(p_union * (p_union + 1e-9).log()).sum(-1).mean()
        return ent_per_head, union_ent

    def _recover_cam(self, o_read: Tensor) -> Tensor:
        """Predict a per-token camera ``exp(xi)`` from the read output (bounded ``xi``, zero-init = identity)."""
        op = o_read.mean(dim=2)  # (B, S, head_dim)
        raw = self.cam_mlp(op).float()
        xi = (self.cam_scale.float() * raw).clamp(-0.5, 0.5)  # (B, S, 6) fp32
        return _se3_first_order(xi)

    def _cam_from_pose(self, o: Tensor) -> Tensor:
        """Return the retrieved camera ``(B, S, 4, 4)`` (c2w, fp32) from the pose channels of the raw read.

        The code comes back scaled by the retrieved mass, so ``t / mass`` is the mass-weighted mean
        translation and the 6D rotation block is Gram-Schmidt normalized. An empty read gives the identity.
        """
        p = o[..., -self.value_pose_channels :].float().mean(dim=2)  # (B, S, pc)
        mass = p[..., 9:10]
        t = p[..., :3] / mass.clamp_min(1e-4)
        b1 = F.normalize(p[..., 3:6], dim=-1)
        a2 = p[..., 6:9]
        b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
        R = torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-1)  # columns
        M = torch.eye(4, device=o.device, dtype=torch.float32).expand(*p.shape[:-1], 4, 4).clone()
        M[..., :3, :3] = R
        M[..., :3, 3] = t
        eye = torch.eye(4, device=o.device, dtype=torch.float32).expand_as(M)
        return torch.where((mass > 1e-3)[..., None], M, eye)

    def _read_pose_xattn(
        self,
        hidden: Tensor,
        retrieved: Tensor,
        tpf: int,
        cam_M: Tensor | None = None,
        cam_src: Tensor | None = None,
        rep_read_tok: Tensor | None = None,
    ) -> Tensor:
        """Let each frame's prediction tokens (Q) cross-attend to its retrieved tokens (KV).

        ``cam_M``: the leading ``xattn_cam_dim`` key channels are PRoPE-warped by the recovered camera.
        ``cam_src`` (``read_pose_exact``): full PRoPE with exact cameras, Q by ``w2c_t^T``, K/V by ``c2w_src``,
        O by ``w2c_t``, so the score and value carry the relative camera exactly.
        """
        h, b = self.xattn_heads, hidden.shape[0]
        if cam_src is not None:
            dc = self.xattn_cam_dim
            m = scale_mask(self.trans_coeff, hidden.device)
            P_t = torch.linalg.inv(rep_read_tok.float()) * m  # w2c of the target (B, S, 4, 4)
            P_s_inv = cam_src * m  # c2w of the retrieved content
            q = rearrange(self.xattn_q(self.xattn_norm(hidden)), "b s (h d) -> b s h d", h=h)
            k = rearrange(self.xattn_k(retrieved), "b s (h d) -> b s h d", h=h)
            v = rearrange(self.xattn_v(retrieved), "b s (h d) -> b s h d", h=h)
            q = torch.cat([_apply_cam_blockdiag(q[..., :dc], P_t.transpose(-2, -1)), q[..., dc:]], dim=-1)
            k = torch.cat([_apply_cam_blockdiag(k[..., :dc], P_s_inv), k[..., dc:]], dim=-1)
            v = torch.cat([_apply_cam_blockdiag(v[..., :dc], P_s_inv), v[..., dc:]], dim=-1)
            q, k, v = (rearrange(x, "b (f p) h d -> (b f) p h d", p=tpf) for x in (q, k, v))
            o = rearrange(flash_attn_func(q, k, v), "(b f) p h d -> b (f p) h d", b=b)
            o = torch.cat([_apply_cam_blockdiag(o[..., :dc], P_t), o[..., dc:]], dim=-1)
            return self.xattn_o(rearrange(o, "b s h d -> b s (h d)"))

        q = rearrange(self.xattn_q(self.xattn_norm(hidden)), "b (f p) (h d) -> (b f) p h d", p=tpf, h=h)
        v = rearrange(self.xattn_v(retrieved), "b (f p) (h d) -> (b f) p h d", p=tpf, h=h)
        k = rearrange(self.xattn_k(retrieved), "b s (h d) -> b s h d", h=h)  # (B, S, h, d_x)
        if cam_M is not None:
            dc = self.xattn_cam_dim
            k = torch.cat([_apply_cam_blockdiag(k[..., :dc], cam_M.to(k.dtype)), k[..., dc:]], dim=-1)

        k = rearrange(k, "b (f p) h d -> (b f) p h d", p=tpf)
        # flash-attn rather than SDPA: its bf16 backward stays finite under the saturated softmax the warped
        # keys induce, where SDPA can return NaN gradients for q.
        o = flash_attn_func(q, k, v)
        out = self.xattn_o(rearrange(o, "(b f) p h d -> b (f p) (h d)", b=b))
        return out

    def _apply_read(self, hidden: Tensor, o: Tensor, tpf: int, rep_read_tok: Tensor | None) -> Tensor:
        """Compose a raw GSA read ``o`` ``(B, S, H, head_dim)`` into the prediction stream ``(B, S, dim)``.

        Shared by :meth:`forward` and :meth:`read_from_state`: GTA output un-warp, ``o_proj``, the
        within-frame read-pose cross-attention (``tpf > 1``) and the residual MLP.
        """
        o_read = o if self.read_pose_prope else None  # raw read, for the camera recovery
        # Re-pose the SE(3) channels into the query frame.
        if self.gta_value_warp and rep_read_tok is not None:
            o = unwarp_output(o, rep_read_tok, self.trans_coeff, self.gta_se3_dim)

        o = rearrange(o, "b s h d -> b s (h d)")
        o = self.o_proj(self.g_norm(F.silu(o)))
        hidden = hidden + o

        if self.read_pose_attn and tpf > 1:
            if self.read_pose_exact:
                cam_src = self._cam_from_pose(o_read)
                hidden = hidden + self._read_pose_xattn(
                    hidden, o, tpf, cam_src=cam_src, rep_read_tok=rep_read_tok
                )
            else:
                cam_M = self._recover_cam(o_read) if self.read_pose_prope else None
                hidden = hidden + self._read_pose_xattn(hidden, o, tpf, cam_M)

        hidden = hidden + self.mlp(self.mlp_norm(hidden))
        return hidden

    def _own_query(self, addr_k: Tensor, k_time: Tensor | None, rep_own_tok: Tensor | None) -> Tensor:
        """Return the own-pose read query: the read path of :meth:`read_from_state` on the write address."""
        q = self._read_act(self.q_norm(self._read_addr(addr_k, "q")))
        if self.temporal_rope_dim > 0 and k_time is not None:
            q = self.rope1d(q, k_time)

        if self.gta_qk_warp and rep_own_tok is not None:
            q = warp_query(q, rep_own_tok, self.trans_coeff, self.gta_se3_dim)

        if self.content_key_dim > 0:  # pose-only query: the content block stays zero
            q = torch.cat([q.new_zeros(*q.shape[:-1], self.content_key_dim), q], dim=-1)

        return self._apply_read_temp(q)

    def _hier_own_read(
        self,
        k: Tensor,
        v: Tensor,
        s: Tensor,
        g: Tensor,
        addr_k: Tensor,
        k_time: Tensor | None,
        rep_own_tok: Tensor | None,
        tpf: int,
        initial_state: tuple[Tensor, Tensor] | None = None,
        output_final_state: bool = False,
        use_chunk: bool = True,
    ) -> tuple[Tensor, list]:
        """Read each frame's own pose before it is written, for the hierarchical write stream.

        Position t queries the pose of frame t+1 against the state of frames <= t and the output is shifted
        one frame forward, so the content update of frame t+1 holds what the memory knew about its pose
        before it was written (frame 0 gets zeros).

        Returns:
            ``(o_own, final_state)``.
        """

        def nxt(x: Tensor) -> Tensor:  # frame t's tokens take frame t+1's values (last frame: its own)
            return torch.cat([x[:, tpf:], x[:, -tpf:]], dim=1)

        q = self._own_query(
            nxt(addr_k),
            nxt(k_time) if k_time is not None else None,
            nxt(rep_own_tok) if rep_own_tok is not None else None,
        ).to(k.dtype)

        gsa = chunk_gsa if use_chunk else fused_recurrent_gsa
        o, fstate = gsa(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g,
            scale=self.scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        o = torch.cat([torch.zeros_like(o[:, :tpf]), o[:, :-tpf]], dim=1)
        return o, fstate

    def _hier_content_update(self, content: Tensor, o_own: Tensor, rep_own_tok: Tensor | None) -> Tensor:
        """Fold the own-pose read ``o_own`` ``(B, S, H, head_dim)`` into the next layer's content stream."""
        if self.gta_value_warp and rep_own_tok is not None:
            o_own = unwarp_output(o_own, rep_own_tok, self.trans_coeff, self.gta_se3_dim)

        o_own = rearrange(o_own, "b s h d -> b s (h d)")
        return content + self.c_proj(self.c_norm(F.silu(o_own)))

    def read_from_state(
        self,
        hidden: Tensor,
        addr_q: Tensor | None,
        q_time: Tensor | None,
        state: tuple[Tensor, Tensor],
        use_chunk: bool = False,
        rep_read_tok: Tensor | None = None,
        tpf: int = 0,
        debug: dict | None = None,
    ) -> Tensor:
        """Read this layer write-free from a frozen slot ``state`` (the coarse-draft path).

        Queries the state with the target poses while writing nothing (``s = g = 0``), then composes through
        the same :meth:`_apply_read` tail as :meth:`forward`.

        Args:
            hidden: ``(B, R, dim)`` prediction stream for the read tokens.
            addr_q: ``(B, R, H, head_dim)`` read-query addresses.
            q_time: ``(B, R)`` long target frame per token for the temporal RoPE, or None.
            state: ``(hk, hv)`` frozen slot state.
            use_chunk: Use the parallel ``chunk_gsa`` instead of ``fused_recurrent_gsa``.
            rep_read_tok: GTA target-frame matrices for the query and output warps, or None.
            tpf: Tokens per frame, for the read-pose cross-attention.
            debug: Diagnostics only; records ``read_score`` (fp32 slot scores) and ``read_p`` (their softmax).

        Returns:
            ``(B, R, dim)`` updated prediction stream.
        """
        H = self.num_heads
        q = self._build_read_query(addr_q, hidden, rep_read_tok)

        if self.temporal_rope_dim > 0 and q_time is not None:
            q = self.rope1d(q, q_time)

        if self.gta_qk_warp and rep_read_tok is not None:  # matches the warped keys in the frozen state
            q = warp_query(q, rep_read_tok, self.trans_coeff, self.gta_se3_dim)

        q = self._apply_read_temp(q)

        tdt = hidden.dtype
        q = q.to(tdt)
        if debug is not None:  # the final query, exactly what the kernel scores
            score = self._read_slot_scores(q, state[0])
            debug["read_score"] = score.detach()
            debug["read_p"] = score.softmax(dim=-1).detach()

        R = q.shape[1]
        k_zero = torch.zeros_like(q)  # k/v/s/g = 0: the read leaves the state untouched
        v_zero = q.new_zeros(q.shape[0], R, H, self.head_dim)
        s_zero = q.new_zeros(q.shape[0], R, H, self.num_slots)
        g_zero = q.new_zeros(q.shape[0], R, H, self.num_slots)

        gsa = chunk_gsa if use_chunk else fused_recurrent_gsa
        o, _ = gsa(
            q=q,
            k=k_zero,
            v=v_zero,
            s=s_zero,
            g=g_zero,
            scale=self.scale,
            initial_state=state,
            output_final_state=False,
        )
        return self._apply_read(hidden, o, tpf, rep_read_tok)

    def forward(
        self,
        hidden: Tensor,
        content: Tensor,
        addr_k: Tensor,
        addr_q: Tensor,
        q_time: Tensor | None = None,
        k_time: Tensor | None = None,
        initial_state: tuple[Tensor, Tensor] | None = None,
        disable_writes: bool = False,
        output_final_state: bool = False,
        rep_write_tok: Tensor | None = None,
        rep_read_tok: Tensor | None = None,
        rep_own_tok: Tensor | None = None,
        tpf: int = 0,
        debug: dict | None = None,
        route_cells: Tensor | None = None,
        write_mask_tok: Tensor | None = None,
        pose_write_tok: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, ...]:
        """Write the content and read the target into the prediction stream.

        Args:
            hidden: ``(B, S, dim)`` prediction stream (residual).
            content: ``(B, S, dim)`` fixed content (the memory values).
            addr_k: ``(B, S, H, head_dim)`` per-token frame addresses (write keys and routing).
            addr_q: ``(B, S, H, head_dim)`` per-token target addresses (read queries).
            q_time: ``(B, S)`` long target frame per query (temporal RoPE), or None.
            k_time: ``(B, S)`` long write frame per key (temporal RoPE), or None.
            initial_state: ``(hk, hv)`` slot state to start from; None = zeros.
            disable_writes: Zero the write gate and the log-decay so the carried state is read frozen.
            output_final_state: Also return the final ``(hk, hv)``.
            rep_write_tok: ``(B, S, 4, 4)`` GTA write-frame matrices, or None.
            rep_read_tok: ``(B, S, 4, 4)`` GTA target-frame matrices, or None.
            rep_own_tok: ``(B, S, 4, 4)`` GTA own-frame matrices for the hierarchical own-pose read, or None.
            tpf: Tokens per frame, for the read-pose cross-attention.
            debug: Diagnostics only; records the routing and gate tensors (before ``disable_writes`` and
                the dtype cast) plus ``k`` and ``v`` as fed to the GSA kernel.
            route_cells: ``(B, S, H)`` fixed destinations under ``router_type=grid``.
            write_mask_tok: ``(B, S, 1, 1)`` bool; ``False`` tokens get no route, so ``s = g = 0``.
            pose_write_tok: ``(B, S, value_pose_channels)`` writer pose codes for the value channels.

        Returns:
            ``(B, S, dim)`` updated prediction stream; with ``hier_write`` the updated content is appended,
            with ``output_final_state`` the final ``(hk, hv)``.
        """
        H = self.num_heads
        k, addr_k_flat = self._build_write_key(addr_k, content, rep_write_tok)
        q = self._build_read_query(addr_q, hidden, rep_read_tok)

        if self.temporal_rope_dim > 0 and q_time is not None:
            q = self.rope1d(q, q_time)
            k = self.rope1d(k, k_time)

        v = rearrange(self.v_proj(content), "b s (h d) -> b s h d", h=H)
        if self.v_silu:
            v = F.silu(v)

        if self.gta_value_warp and rep_write_tok is not None:  # canonicalize the SE(3) channels at write
            v = warp_key_or_value(v, rep_write_tok, self.trans_coeff, self.gta_se3_dim)

        if self.value_pose_channels > 0 and pose_write_tok is not None:
            # The writer's camera in the trailing value channels of every head (outside the warped block).
            pc = self.value_pose_channels
            code = pose_write_tok.to(v.dtype)[:, :, None, :].expand(-1, -1, H, -1)
            v = torch.cat([v[..., :-pc], code], dim=-1)

        # Score-side GTA: canonicalize the write key, transpose-warp the read query by the target camera.
        if self.gta_qk_warp and rep_write_tok is not None and rep_read_tok is not None:
            k = warp_key_or_value(k, rep_write_tok, self.trans_coeff, self.gta_se3_dim)
            q = warp_query(q, rep_read_tok, self.trans_coeff, self.gta_se3_dim)

        q = self._apply_read_temp(q)

        s_multihot = self._route(addr_k_flat, debug=debug, route_cells=route_cells)  # (B, S, H, M)
        if write_mask_tok is not None:  # held-out frames: no route, so s = g = 0 exactly
            s_multihot = s_multihot * write_mask_tok.to(s_multihot.dtype)
            if debug is not None:  # the state replay needs the masked routes
                debug["s_multihot"] = s_multihot.detach()

        s, f = self._slot_gates(content, s_multihot, debug=debug)

        if disable_writes:
            s = torch.zeros_like(s)
            f = torch.zeros_like(f)

        # The Triton kernel of chunk_gsa rejects mixed dtypes; align q/k/s/f to v.dtype.
        tdt = v.dtype
        q, k, s, f = q.to(tdt), k.to(tdt), s.to(tdt), f.to(tdt)

        if debug is not None:  # the exact write key/value fed to the GSA kernel
            debug["k"] = k.detach()
            debug["v"] = v.detach()

        o, fstate = chunk_gsa(
            q=q,
            k=k,
            v=v,
            s=s,
            g=f,
            scale=self.scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        hidden = self._apply_read(hidden, o, tpf, rep_read_tok)

        if self.hier_write:
            # A second, read-before-write read produces the next layer's content.
            o_own, _ = self._hier_own_read(
                k, v, s, f, addr_k, k_time, rep_own_tok, tpf, initial_state=initial_state
            )
            content_out = self._hier_content_update(content, o_own, rep_own_tok)
            if output_final_state:
                return hidden, content_out, fstate

            return hidden, content_out

        if output_final_state:  # fstate = (hk, hv), differentiable
            return hidden, fstate

        return hidden
