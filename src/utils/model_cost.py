"""Parameter and FLOP accounting for the evaluation tasks.

Parameters come from ``fvcore.nn.parameter_count`` and FLOPs from
``torch.utils.flop_counter.FlopCounterMode``, which counts free-function workloads and reports
FLOPs rather than MACs.

flex_attention is a HigherOrderOperator torch 2.10's counter cannot see (pytorch#134385);
:class:`_FlopCounterFlex` teaches the dispatch mode to count it.

Note:
    The fla GSA kernels of the slot memory are raw Triton behind a custom autograd Function, so
    they never reach ``__torch_dispatch__`` and contribute zero to any dispatcher- or hook-based
    tally. The measured number covers projections, pooler / detokenizer attention and the Plucker
    conv stem, but not the state recurrence; :func:`gsa_flops` supplies that term analytically,
    reported as a separate field.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import torch
from fvcore.nn import parameter_count
from torch.utils.flop_counter import FlopCounterMode, _FlopCounterMode, sdpa_flop_count

_FLEX_HOP = getattr(torch.ops.higher_order, "flex_attention", None)
_FLA_CHUNK = 64  # fla's default chunk_size for chunk_gsa / chunk_simple_gla


class _FlopCounterFlex(_FlopCounterMode):
    """FlopCounterMode's dispatch mode, extended to count the ``flex_attention`` HOP.

    torch 2.10's ``_handle_higher_order_ops`` implements only ``cond`` (pytorch#134385; HOP support
    landed in pytorch#167224), and ``register_flop_formula`` type-asserts ``OpOverloadPacket`` so it
    cannot fill the gap; the handler is overridden instead.

    FLOPs are torch's own :func:`sdpa_flop_count` over the q/k/v shapes, scaled by the BlockMask's
    measured block density so a sparse mask is not billed as dense; an unrecognizable mask structure
    falls back to dense, i.e. an upper bound.
    """

    def _handle_higher_order_ops(self, func, types, args, kwargs):
        if _FLEX_HOP is None or func is not _FLEX_HOP:
            return super()._handle_higher_order_ops(func, types, args, kwargs)

        out = func(*args, **kwargs)
        try:
            q, k, v = args[0], args[1], args[2]
            flops = sdpa_flop_count(q.shape, k.shape, v.shape)
            density = _block_mask_density(args)
            counted = int(flops * density)
            for par in set(self.counter.mod_tracker.parents):
                self.counter.flop_counts[par][_FLEX_HOP] += counted
        except Exception as e:  # noqa: BLE001 -- never break the traced call over accounting
            print(f"[model-cost] flex_attention FLOPs not counted: {type(e).__name__}: {e}")

        return out


def _block_mask_density(args) -> float:
    """Return the fraction of the q x kv block grid a flex BlockMask attends; 1.0 if unrecognizable.

    The HOP passes the mask as a flat tuple of tensors, not a ``BlockMask``: entry 0 is
    ``kv_num_blocks`` ``(B, H, n_q_blocks)``, the number of KV blocks each query block attends, and
    a later ``full_kv_num_blocks`` carries the fully-unmasked ones when present.
    """
    bm = next((a for a in args[3:] if isinstance(a, (tuple, list)) and a and torch.is_tensor(a[0])), None)
    if bm is None:
        return 1.0

    kv_num = bm[0]
    n_q_blocks = int(kv_num.shape[-1])
    attended = float(kv_num.sum())
    full = next((t for t in bm[1:] if torch.is_tensor(t) and t.shape == kv_num.shape), None)
    if full is not None:
        attended += float(full.sum())

    n_kv_blocks = max(int(max(float(kv_num.max()), 1.0)), n_q_blocks)
    total = kv_num.numel() / n_q_blocks * n_q_blocks * n_kv_blocks
    return min(1.0, attended / total) if total > 0 else 1.0


@contextlib.contextmanager
def eager_flex_attention():
    """Swap the compiled flex_attention for the eager HOP for the duration of the context.

    Tracing ``torch.compile(flex_attention)`` under the counter fails on the untraceable
    ``torch._safe_softmax``, and dynamo caches that failure, so every later call would fail too.
    The eager HOP measures correctly and leaves no cache entry.

    The eager path materializes the full ``(B, H, S, S)`` scores, so it is O(S^2) in memory and can
    run out of memory on a long clip; :func:`measure_flops` catches that and degrades to
    params-only.
    """
    from torch.nn.attention.flex_attention import flex_attention

    import src.model.chunkwise_attn.attention as attn_mod

    orig = attn_mod._flex_attention_compiled
    attn_mod._flex_attention_compiled = flex_attention
    try:
        yield
    finally:
        attn_mod._flex_attention_compiled = orig


def count_params(model: torch.nn.Module, top_k: int = 6) -> dict:
    """Return total / trainable parameter counts plus the largest top-level submodules (via fvcore)."""
    counts = parameter_count(model)  # {"": total, "blocks": ..., "blocks.0": ...}
    top = {k: int(v) for k, v in counts.items() if k and "." not in k}
    return {
        "total": int(counts[""]),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "by_module": dict(sorted(top.items(), key=lambda x: -x[1])[:top_k]),
    }


def _chunked_stage(chunk: int, d_in: int, d_out: int) -> int:
    """Return the per-token FLOPs of one chunked linear-attention stage (fla ``chunk_*`` kernels).

    Per C-token chunk, from fla's own reference (``simple_gla/naive.py:naive_chunk_simple_gla``):
        attn    = q @ k^T          2*C^2*d_in      o_inter = (q*decay) @ S   2*C*d_in*d_out
        attn @ v                   2*C^2*d_out     S       = S*decay + k^T@v 2*C*d_in*d_out
    Dividing by C gives ``2*C*(d_in + d_out) + 4*d_in*d_out`` per token. The first term is the
    intra-chunk attention, quadratic in the chunk width and absent from the recurrent form.
    """
    return 2 * chunk * (d_in + d_out) + 4 * d_in * d_out


def _recurrent_stage(d_in: int, d_out: int) -> int:
    """Return the per-token FLOPs of one recurrent linear-attention stage (fla ``fused_recurrent_*``).

    From ``gsa/naive.py`` / ``simple_gla/naive.py``: state update ``h = h*g + k (x) v`` is
    ``3*d_in*d_out`` (decay mul + outer mul + add) and readout ``(q*h).sum`` is ``2*d_in*d_out``.
    """
    return 5 * d_in * d_out


def gsa_flops(
    n_write: int,
    n_read: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    num_slots: int,
    value_dim: int | None = None,
    write_chunk_size: int | None = None,
    read_chunk_size: int | None = None,
) -> int:
    """Return the analytic FLOPs of the GSA recurrence, which no dispatcher-level counter can see.

    GSA is two chained stages, ``hk`` (K x M) then ``hv`` (M x V), and every token pays both.
    ``n_write`` and ``n_read`` are two disjoint groups of tokens that may run through different
    kernels: the write path of ``slot_layer.py`` calls ``chunk_gsa``, while ``read_from_state``
    defaults to ``use_chunk=False``, i.e. ``fused_recurrent_gsa``. Pass the chunk widths
    accordingly.

    Args:
        n_write: Write tokens pushed through the recurrence (frames x tokens-per-frame).
        n_read: Read tokens queried against the frozen state.
        num_layers: Memory layers.
        num_heads: Heads per layer.
        head_dim: Key width K per head.
        num_slots: Slots M per head.
        value_dim: Value width V; defaults to ``head_dim``.
        write_chunk_size: fla chunk width for write tokens (fla default 64); None = recurrent.
        read_chunk_size: Same for read tokens; None = recurrent.

    Returns:
        The FLOP count over all layers, heads and tokens.
    """
    k_dim, m_dim = head_dim, num_slots
    v_dim = head_dim if value_dim is None else value_dim

    def per_token(chunk: int | None) -> int:
        if chunk:
            return _chunked_stage(chunk, k_dim, m_dim) + _chunked_stage(chunk, m_dim, v_dim)
        return _recurrent_stage(k_dim, m_dim) + _recurrent_stage(m_dim, v_dim)

    return int(
        num_layers * num_heads * (n_write * per_token(write_chunk_size) + n_read * per_token(read_chunk_size))
    )


def recurrence_flops(memory: torch.nn.Module, n_write: int, n_read: int) -> int | None:
    """Return the analytic FLOPs of a slot memory's GSA state recurrence.

    The write path runs the chunked kernel and the read path the recurrent one; the chunked form carries
    a term quadratic in the chunk width, so billing both as recurrent would undercount the writes.

    Args:
        memory: The memory model.
        n_write: Write tokens pushed through the recurrence (frames x tokens-per-frame).
        n_read: Read tokens queried against the frozen state.

    Returns:
        The count, or None for a memory that exposes no ``head_dim``.
    """
    if not hasattr(memory, "head_dim"):
        return None

    dims = (memory.num_layers, memory.num_heads, memory.head_dim)
    kernels = {"write_chunk_size": _FLA_CHUNK, "read_chunk_size": None}
    return gsa_flops(n_write, n_read, *dims, memory.num_slots, **kernels)


def measure_flops(fn: Callable[[], object]) -> tuple[int | None, dict[str, int]]:
    """Measure the ATen FLOPs of one call of ``fn``.

    Excludes Triton kernels (see the module docstring). ``fn`` is run once for real, so it should
    be a representative workload, and not the call whose output gets scored: FlopCounterMode
    decomposes unregistered ops, which perturbs the result.

    Returns:
        ``(total, per_op)``, or ``(None, {})`` on failure, so that cost accounting never aborts an
        evaluation.
    """
    try:
        fc = FlopCounterMode(display=False)
        fc.flop_counts.clear()
        # Enter only the dispatch mode: ModuleTracker's hooks fail under no_grad. All counts still
        # land in the "Global" bucket, the only one reported.
        with _FlopCounterFlex(fc):
            fn()

        per_op = {str(op): int(v) for op, v in fc.get_flop_counts().get("Global", {}).items()}
        return int(fc.get_total_flops()), per_op
    except Exception as e:  # noqa: BLE001 -- instrumentation is best-effort, never fatal
        print(f"[model-cost] FLOP measurement skipped: {type(e).__name__}: {e}")
        return None, {}


def cost_report(
    model: torch.nn.Module,
    aten_flops: int | None = None,
    gsa: int | None = None,
    shape: dict | None = None,
    per_op: dict | None = None,
) -> dict:
    """Assemble the ``cost`` payload written into ``metrics.json``.

    ``aten_measured`` and ``gsa_analytic`` stay separate fields, plus their sum: one is measured and
    one is derived.
    """
    out: dict = {"params": count_params(model)}
    if aten_flops is not None:
        out["flops"] = {
            "aten_measured": int(aten_flops),
            "gsa_analytic": None if gsa is None else int(gsa),
            "total": int(aten_flops + (gsa or 0)),
            "per_episode": True,
            "note": "aten_measured excludes fla Triton GSA kernels; gsa_analytic covers them",
        }
        if shape:
            out["flops"]["shape"] = shape
        if per_op:
            out["flops"]["per_op"] = dict(sorted(per_op.items(), key=lambda x: -x[1])[:8])

    return out


def memory_rollout_cost(
    model: torch.nn.Module,
    rollout: Callable[[], dict],
    prefill_key: str,
    shape: dict,
) -> dict:
    """Return the ``cost`` payload of one AR rollout of a memory-holding DiT.

    The rollout runs under the FLOP counter, so the count covers every memory read (the coarse draft)
    and Euler step. The memory's Triton recurrence is added analytically (:func:`recurrence_flops`),
    from the rollout's own latent split.

    Args:
        model: The DiT; its memory is ``model.ssm``.
        rollout: Runs the episode and returns its output dict (``pf_mse`` and the decoded prefill video).
        prefill_key: Key of the decoded ground-truth prefill video in that dict.
        shape: Entries appended to the payload's shape block.

    Returns:
        The :func:`cost_report` payload.
    """
    holder: dict = {}

    def _run() -> None:
        holder["out"] = rollout()

    aten, per_op = measure_flops(_run)

    ssm = model.ssm
    n_gen = int(len(holder["out"]["pf_mse"]))  # generated latent frames
    n_mem = int(holder["out"][prefill_key].shape[0] - 1) // 4 + 1  # prefill-owned latents
    tpf = int(getattr(ssm, "pool_K", None) or 1)
    gsa = None if aten is None else recurrence_flops(ssm, n_mem * tpf, n_gen * tpf)
    shape = {"write_frames": n_mem, "read_frames": n_gen, "tokens_per_frame": tpf, **shape}

    return cost_report(model, aten_flops=aten, gsa=gsa, shape=shape, per_op=per_op)


def peak_vram_gb() -> dict:
    """Return the peak CUDA memory of this process so far, in GB.

    The peak is never reset, so it covers the whole process (weights, VAE and the scoring loop).
    ``reserved`` is what the caching allocator held from the driver and tracks nvidia-smi better
    than ``allocated``; neither counts the CUDA context, so ``reserved`` is a lower bound.
    """
    if not torch.cuda.is_available():
        return {"allocated": None, "reserved": None}

    gb = 1024**3
    return {
        "allocated": round(torch.cuda.max_memory_allocated() / gb, 3),
        "reserved": round(torch.cuda.max_memory_reserved() / gb, 3),
    }


def format_cost(rep: dict) -> str:
    """Format a :func:`cost_report` payload as a one-line summary."""
    p = rep["params"]
    s = f"params {p['total'] / 1e6:.2f}M (trainable {p['trainable'] / 1e6:.2f}M)"
    f = rep.get("flops")
    if f:
        s += f" | FLOPs/episode {f['total'] / 1e12:.2f} T (aten {f['aten_measured'] / 1e12:.2f} T" + (
            f" + gsa {f['gsa_analytic'] / 1e12:.2f} T)" if f.get("gsa_analytic") else ")"
        )

    return s
