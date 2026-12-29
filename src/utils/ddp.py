"""DDP helpers shared by the trainers, the multi-GPU evals and the rollouts."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def ddp_setup() -> tuple[int, int, int, bool, torch.device]:
    """Initialize the NCCL process group when launched under torchrun.

    Returns:
        ``(rank, local_rank, world, is_main, device)``; ``(0, 0, 1, True, cuda)`` outside torchrun, where
        nothing distributed is set up.
    """
    if "LOCAL_RANK" not in os.environ:
        return 0, 0, 1, True, torch.device("cuda")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ.get("RANK", local_rank))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    # 1h collective timeout: eval runs only on rank 0 while the others wait in maybe_barrier();
    # a long eval must not trip the default watchdog timeout and abort the barrier.
    dist.init_process_group(
        backend="nccl", timeout=timedelta(hours=1), device_id=torch.device(f"cuda:{local_rank}")
    )
    return rank, local_rank, world, rank == 0, torch.device(f"cuda:{local_rank}")


def is_dist() -> bool:
    """Return whether a process group is up."""
    return dist.is_available() and dist.is_initialized()


def maybe_barrier():
    """Wait for every rank, when there is a process group."""
    if is_dist():
        dist.barrier()


def unwrap(model):
    """Return the underlying model through any DDP wrapper."""
    return model.module if hasattr(model, "module") else model
