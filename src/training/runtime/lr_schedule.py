"""Learning-rate schedule for the trainer: cosine warmup + resume catch-up ramp."""

from __future__ import annotations

import math


def cosine_warmup(step: int, warmup: int, total: int, min_ratio: float) -> float:
    """Return the base LR factor: linear warmup over [0, warmup), then a cosine from 1 to ``min_ratio``."""
    if step < warmup:
        return step / max(1, warmup)

    prog = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def schedule_factor(
    step: int,
    warmup: int,
    total: int,
    min_ratio: float,
    resume_start_step: int,
    resume_start_ratio: float,
    resume_ramp_steps: int,
    schedule_offset: int = 0,
) -> float:
    """Return the LR factor of ``step``, with a cosine-shaped catch-up ramp after a resume.

    The schedule runs at ``step + schedule_offset``: a warm resume (the loop restarts at 1 after N trained
    steps) passes ``schedule_offset = N`` so the curve continues instead of restarting the warmup.

    For ``resume_ramp_steps`` steps from ``resume_start_step`` the factor cosine-interpolates from
    ``resume_start_ratio`` (the checkpoint's LR ratio) to the schedule's value at the end of the ramp, so
    the LR slides onto the base schedule. ``resume_start_ratio <= 0`` or ``resume_ramp_steps <= 0``
    disables the ramp.
    """
    schedule_step = step + schedule_offset
    if resume_start_ratio > 0 and resume_ramp_steps > 0 and step < resume_start_step + resume_ramp_steps:
        ramp_end_schedule_step = resume_start_step + resume_ramp_steps - 1 + schedule_offset
        target = cosine_warmup(ramp_end_schedule_step, warmup, total, min_ratio)
        frac = (step - resume_start_step + 1) / resume_ramp_steps
        return resume_start_ratio + (target - resume_start_ratio) * 0.5 * (1 - math.cos(math.pi * frac))

    return cosine_warmup(schedule_step, warmup, total, min_ratio)
