"""Compute total GFLOPs from a PyTorch profiler Chrome trace, including flash attention.

PyTorch's built-in `with_flops=True` only counts ops in its hardcoded registry
(addmm, mm, conv, etc.) and silently skips flash_attn ops. This script reads
the trace JSON, extracts tensor shapes from the `Input Dims` field (present for
flash_attn ops even when record_shapes=False), and adds the missing FLOPs.

Flash attention FLOP formulas (per call):
  forward:  4 * S_q * S_k * H * D    (QK^T and softmax(.) V, each 2 * S_q * S_k * H * D)
  backward: 10 * S_q * S_k * H * D   (dQ, dK, dV, dA, dS: five products of 2 * S_q * S_k * H * D)

where S_q/S_k = max sequence length (varlen), H = num_heads, D = head_dim.

The trace is the JSON written by ``torch.profiler``'s ``export_chrome_trace``.

Usage:
    python src/profiling/flop_count.py path/to/trace.json
    python src/profiling/flop_count.py path/to/profiling_dir/
"""

import argparse
import json
import sys
from pathlib import Path


def _prod(dims: list) -> int:
    r = 1
    for d in dims:
        r *= d
    return r


def _matmul_flops(a: list, b: list) -> int:
    """Return 2 * M * K * N for [..., M, K] x [..., K, N]."""
    if len(a) < 2 or len(b) < 2:
        return 0
    batch = _prod(a[:-2]) if len(a) > 2 else 1
    M, K, N = a[-2], a[-1], b[-1]
    return 2 * batch * M * K * N


def _pytorch_op_flops(name: str, dims: list) -> int:
    """Return the FLOPs PyTorch's built-in counter assigns to a matmul-like op, from its Input Dims."""
    if name in ("aten::mm", "aten::bmm"):
        if len(dims) >= 2:
            return _matmul_flops(dims[0], dims[1])
    elif name == "aten::addmm":
        # addmm(c, a, b, ...): dims[1] and dims[2] are the matmul operands
        if len(dims) >= 3:
            return _matmul_flops(dims[1], dims[2])
    elif name == "aten::linear":
        if len(dims) >= 2:
            return _matmul_flops(dims[0], dims[1])
    return 0


def _flash_attn_flops(event: dict) -> int:
    """Return FLOPs for a single flash_attn varlen forward or backward call."""
    name = event.get("name", "")
    args = event.get("args", {})
    dims = args.get("Input Dims", [])
    if not dims:
        return 0

    # q is always first arg: [total_tokens, H, D]
    q_dims = dims[0]
    if len(q_dims) < 3:
        return 0
    H, D = q_dims[1], q_dims[2]

    # max_seqlen_q / max_seqlen_k are scalar args at positions 5 and 6
    concrete = args.get("Concrete Inputs", [])
    try:
        S_q = int(float(concrete[5])) if len(concrete) > 5 and concrete[5] else q_dims[0]
        S_k = int(float(concrete[6])) if len(concrete) > 6 and concrete[6] else q_dims[0]
    except (ValueError, IndexError):
        S_q = S_k = q_dims[0]

    if "forward" in name:
        return 4 * S_q * S_k * H * D
    elif "backward" in name:
        return 10 * S_q * S_k * H * D
    return 0


def _count_active_steps(events: list) -> int:
    """Return the number of distinct ProfilerStep#N events in the trace (at least 1)."""
    step_ids = {
        e["name"] for e in events if e.get("name", "").startswith("ProfilerStep#") and e.get("ph") == "X"
    }
    return len(step_ids) if step_ids else 1


def count_flops(trace_path: Path) -> dict:
    """Return per-step GFLOPs of a trace: PyTorch-tracked ops, flash attention forward and backward."""
    with open(trace_path) as f:
        trace = json.load(f)

    events = trace.get("traceEvents", [])
    num_steps = _count_active_steps(events)

    pytorch_flops = 0
    flash_fwd_flops = 0
    flash_bwd_flops = 0
    flash_fwd_calls = 0
    flash_bwd_calls = 0

    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        dims = e.get("args", {}).get("Input Dims", [])

        if "flash_attn" in name:
            if "_flash_attn_varlen_forward" in name:
                flash_fwd_flops += _flash_attn_flops(e)
                flash_fwd_calls += 1
            elif "_flash_attn_varlen_backward" in name:
                flash_bwd_flops += _flash_attn_flops(e)
                flash_bwd_calls += 1
        else:
            pytorch_flops += _pytorch_op_flops(name, dims)

    pytorch_gflops = pytorch_flops / 1e9
    flash_gflops = (flash_fwd_flops + flash_bwd_flops) / 1e9
    total_gflops = pytorch_gflops + flash_gflops

    return {
        "num_steps": num_steps,
        "pytorch_tracked_gflops": pytorch_gflops / num_steps,
        "flash_fwd_gflops": flash_fwd_flops / 1e9 / num_steps,
        "flash_bwd_gflops": flash_bwd_flops / 1e9 / num_steps,
        "flash_fwd_calls": flash_fwd_calls // num_steps,
        "flash_bwd_calls": flash_bwd_calls // num_steps,
        "total_gflops": total_gflops / num_steps,
    }


def main():
    """Print the per-step GFLOPs of every trace named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", help="Chrome trace JSON file or directory containing trace_rank*.json files")
    args = parser.parse_args()

    p = Path(args.path)
    if p.is_dir():
        traces = sorted(p.glob("trace_rank*.json"))
        if not traces:
            print(f"No trace_rank*.json files found in {p}", file=sys.stderr)
            sys.exit(1)
    else:
        traces = [p]

    for trace_path in traces:
        r = count_flops(trace_path)
        print(f"\n{'─' * 60}")
        print(f"Trace: {trace_path.name}  ({r['num_steps']} active steps, values are per-step averages)")
        print(f"{'─' * 60}")
        print(f"  PyTorch-tracked GFLOPs : {r['pytorch_tracked_gflops']:>12,.0f}  (addmm/mm/bmm/linear)")
        print(
            f"  Flash-attn fwd GFLOPs  : {r['flash_fwd_gflops']:>12,.0f}  ({r['flash_fwd_calls']} calls/step)"
        )
        print(
            f"  Flash-attn bwd GFLOPs  : {r['flash_bwd_gflops']:>12,.0f}  ({r['flash_bwd_calls']} calls/step)"
        )
        print(f"  {'─' * 44}")
        print(f"  Total GFLOPs/step      : {r['total_gflops']:>12,.0f}")


if __name__ == "__main__":
    main()
