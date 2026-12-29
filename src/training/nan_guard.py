"""Detect, survive and explain a non-finite training step.

Why one bad tensor becomes a dead run, in order:

  1. ``clip_grad_norm_`` clamps ``max_norm / (total_norm + 1e-6)``, and ``torch.clamp`` propagates
     NaN: a single non-finite gradient multiplies every parameter's gradient by NaN in one step.
  2. Under DDP the all-reduce inside ``backward()`` has already spread one rank's NaN to all ranks.
  3. ``optim.step()`` writes it into the weights and ``ema.update()`` destroys the EMA copy, the last
     clean parameter set in the process.
  4. The next unconditional ``save_checkpoint`` overwrites the healthy ``latest.pt``.

:class:`NanGuard` breaks the chain between (2) and (3). The verdict is all-reduced: a per-rank
decision would let ranks disagree about ``optim.step()``, desynchronising the process group.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch import distributed as dist

__all__ = ["NanGuard", "describe_nonfinite", "skip_nonfinite"]


class NanGuard:
    """Track non-finite steps and decide, identically on every rank, whether to skip.

    Args:
        max_consecutive: Abort after this many consecutive non-finite steps: a one-off blip is worth
            skipping, a persistent source is worth stopping for.

    Attributes:
        n_skipped: Non-finite steps seen over the whole run.
        n_consecutive: Non-finite steps seen in the current unbroken run.
        first_hit: True only on the first non-finite step, so the caller dumps diagnostics once.
    """

    def __init__(self, max_consecutive: int = 10):
        self.max_consecutive = int(max_consecutive)
        self.n_skipped = 0
        self.n_consecutive = 0
        self.first_hit = False

    def step_ok(self, loss: Tensor, gnorm: Tensor, device: torch.device) -> bool:
        """Return True if this step is finite on every rank, and update the counters.

        The two flags are packed into one tensor and reduced with ``MIN``, so all ranks agree.
        Call this after ``clip_grad_norm_`` and before ``optim.step()``: ``gnorm`` is the pre-clip
        norm, which is the earliest scalar that sees a bad gradient anywhere in the model.

        Args:
            loss: The step's scalar loss.
            gnorm: The value ``clip_grad_norm_`` returned (pre-clip total norm).
            device: Device for the reduction tensor.

        Returns:
            True if the step should proceed to ``optim.step()``.
        """
        flags = torch.tensor(
            [float(torch.isfinite(loss).all()), float(torch.isfinite(gnorm).all())],
            device=device,
            dtype=torch.float32,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)

        ok = bool(flags.min() > 0)
        if ok:
            self.n_consecutive = 0
            self.first_hit = False
        else:
            self.first_hit = self.n_skipped == 0
            self.n_skipped += 1
            self.n_consecutive += 1

        return ok

    def should_abort(self) -> bool:
        """Return True once the non-finite steps have run long enough to be a source, not a blip."""
        return self.n_consecutive >= self.max_consecutive


def _finite_report(name: str, x: Tensor | None) -> str:
    """Return a one-line finiteness summary of a tensor, or a placeholder when it is absent."""
    if x is None:
        return f"{name}=<none>"
    if not torch.is_floating_point(x):
        return f"{name}=<{x.dtype}>"

    fin = torch.isfinite(x)
    n_bad = int((~fin).sum())
    if n_bad == 0:
        return f"{name}=finite max|x|={float(x.abs().max()):.4g}"

    mx = float(x[fin].abs().max()) if bool(fin.any()) else float("nan")
    return f"{name}=NON-FINITE {n_bad}/{x.numel()} (finite max|x|={mx:.4g})"


def describe_nonfinite(
    step: int,
    model,
    inputs: dict[str, Tensor | None],
    scenes: list[str] | None = None,
    max_params: int = 12,
) -> str:
    """Build the diagnostic bundle for the first non-finite step.

    Tells whether the data or the model went bad: finite inputs with a non-finite loss means the
    fault is inside the model or optimizer; a non-finite input names the culprit sample instead.
    Built only on detection, so it costs nothing in steady state.

    Args:
        step: Training step.
        model: The (DDP-unwrapped) model, inspected for non-finite params and grads.
        inputs: Named tensors that fed the step, e.g. ``latents`` / ``noisy_gen`` / ``t_gen`` /
            ``v_target`` / ``loss``.
        scenes: The batch's scene ids, so a culprit sample can be pulled from the shards.
        max_params: Cap on how many offending parameter names to list.

    Returns:
        A multi-line report for the log.
    """
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    lines = [f"=== NON-FINITE STEP {step} (rank {rank}) ==="]

    lines.append("inputs:")
    for name, x in inputs.items():
        lines.append(f"  {_finite_report(name, x)}")

    bad_grad, bad_val = [], []
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            bad_grad.append((name, int((~torch.isfinite(p.grad)).sum()), p.grad.numel()))
        if not torch.isfinite(p).all():
            bad_val.append((name, int((~torch.isfinite(p)).sum()), p.numel()))

    n_params = sum(1 for _ in model.parameters())
    lines.append(f"params with NON-FINITE GRAD: {len(bad_grad)}/{n_params}")
    for name, n_bad, n in bad_grad[:max_params]:
        lines.append(f"  {name}\t{n_bad}/{n}")
    lines.append(f"params with NON-FINITE VALUE: {len(bad_val)}/{n_params}")
    for name, n_bad, n in bad_val[:max_params]:
        lines.append(f"  {name}\t{n_bad}/{n}")

    # A single bad grad tensor is the origin; all of them means clip_grad_norm_ already broadcast
    # it (clip_coef is NaN, and clamp propagates NaN to every tensor).
    if bad_grad and len(bad_grad) == n_params:
        lines.append("NOTE: ALL grads non-finite -> clip_grad_norm_ has already broadcast it;")
        lines.append("      the originating tensor is no longer identifiable from grads alone.")

    if scenes:
        lines.append(f"batch scenes ({len(scenes)}): {scenes[:16]}")

    return "\n".join(lines)


def skip_nonfinite(
    guard: NanGuard,
    step: int,
    loss: Tensor,
    gnorm: Tensor,
    model,
    optim,
    inputs: dict,
    batch: dict,
    device,
    *,
    abort_note: str = "aborting rather than training on NaN (see the dump above)",
) -> bool:
    """Return True when the step is non-finite on any rank and must be skipped.

    Call it between ``clip_grad_norm_`` and ``optim.step()``. On a skip it prints the diagnostic bundle
    (first hit only) and clears the gradients; the caller ``continue``s, so neither the optimizer, the EMA
    nor the running metrics see the step.

    Args:
        guard: The run's guard.
        step: Training step.
        loss: The step's loss.
        gnorm: The pre-clip gradient norm.
        model: The (DDP-unwrapped) model.
        optim: The optimizer whose gradients are cleared.
        inputs: Named tensors that fed the step, for the dump.
        batch: The batch, for its scene ids.
        device: This rank's device.
        abort_note: The tail of the abort message.

    Raises:
        RuntimeError: After ``guard.max_consecutive`` non-finite steps in a row.
    """
    if guard.step_ok(loss, gnorm, device):
        return False

    if guard.first_hit:
        dump = {**inputs, "loss": loss.detach()}
        scenes = list(batch.get("scene", []) or [])
        print(describe_nonfinite(step, model, dump, scenes=scenes), flush=True)
    optim.zero_grad(set_to_none=True)
    if guard.should_abort():
        raise RuntimeError(
            f"{guard.n_consecutive} consecutive non-finite steps ending at {step}; {abort_note}"
        )

    return True
