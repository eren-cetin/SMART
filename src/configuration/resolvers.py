"""OmegaConf resolvers used by the Hydra configs; importing this module registers them."""

import logging
from pathlib import Path

from omegaconf import ListConfig, OmegaConf

logger = logging.getLogger(__name__)


def _merge_lists(*args):
    """Concatenate lists and scalars into one list, skipping None."""
    merged = []
    for arg in args:
        if arg is None:
            continue
        if isinstance(arg, (list, ListConfig)):
            merged.extend(arg)
        else:
            merged.append(arg)
    return ListConfig(merged)


def _num_blocks_from_frames(num_frames: int, frames_per_block: int = 3) -> int:
    """Convert a target number of pixel frames to a number of generation blocks.

    Args:
        num_frames: Number of pixel frames to generate, of the form ``4k + 1``.
        frames_per_block: Latent frames per autoregressive block.

    Returns:
        The number of whole blocks that fit in the latent sequence.
    """
    assert (num_frames - 1) % 4 == 0, f"Number of frames must be in form 4k + 1. Currently {num_frames}"
    num_latent_frames = ((num_frames - 1) // 4) + 1
    if num_latent_frames % frames_per_block == 0:
        logger.warning("((num_frames - 1) // 4) + 1) % 3 = 0 needed for exact num_frames")

    num_blocks = num_latent_frames // frames_per_block
    num_frames = 4 * ((num_blocks * frames_per_block) - 1) + 1
    logger.info(f"Generating {num_blocks} blocks -> {num_frames} frames")
    return num_blocks


def _eval_dir(checkpoint_path: str, num_scenes: int) -> str:
    """Derive the eval output directory from a checkpoint path.

    Given ``outputs/.../checkpoints/latest`` return ``outputs/.../eval/latest/s{num_scenes}/gen_{idx}``,
    where ``idx`` is one past the highest existing ``gen_*`` folder.
    """
    ckpt = Path(checkpoint_path).resolve()

    # Fallback when no "checkpoints" component is found on the path.
    experiment_root = ckpt.parent.parent
    ckpt_name = ckpt.name  # e.g. "latest", "step_0005000"
    for parent in [ckpt] + list(ckpt.parents):
        if parent.name == "checkpoints":
            experiment_root = parent.parent
            ckpt_name = ckpt.relative_to(parent).parts[0]
            break

    base = experiment_root / "eval" / ckpt_name / f"s{num_scenes}"
    base.mkdir(parents=True, exist_ok=True)

    existing = [
        int(d.name.split("_", 1)[1])
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("gen_") and d.name.split("_", 1)[1].isdigit()
    ]
    next_idx = max(existing, default=-1) + 1
    return str(base / f"gen_{next_idx}")


def _count_num_list_elements(list_of_vals: list[int | float]):
    """Return the length of a config list."""
    return len(list_of_vals)


def _topk_from_ratio(num_slots: int, ratio: float) -> int:
    """Return the slots written per token for a write-density ratio: ``round(num_slots * ratio)``, min 1.

    Fixing the write density (slots written / total slots) makes ``topk`` track ``num_slots``.

    Usage in a Hydra config::
        topk: ${topk_from_ratio:${model.num_slots},0.5}
    """
    return max(1, round(int(num_slots) * float(ratio)))


OmegaConf.register_new_resolver("merge", _merge_lists)
OmegaConf.register_new_resolver("num_blocks_from_frames", _num_blocks_from_frames)
OmegaConf.register_new_resolver("eval_dir", _eval_dir, use_cache=True)
OmegaConf.register_new_resolver("count", _count_num_list_elements)
OmegaConf.register_new_resolver("topk_from_ratio", _topk_from_ratio)
