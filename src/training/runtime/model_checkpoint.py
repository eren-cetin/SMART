"""Checkpoint save, load and resume shared by every trainer.

* ``save_checkpoint`` always writes a ``<name>.train_state.pt`` sidecar carrying ``step`` and
  ``schedule_offset``; the optimizer, RNG state and wandb run id are added only with
  ``with_optim=True``, so step snapshots stay small.
* ``maybe_resume`` reads ``step`` and ``schedule_offset`` from the sidecar, and resumes the optimizer
  when the sidecar carries it.
* ``maybe_load_pretrained_wan`` is a no-op when ``checkpoint_paths.resume`` is set, so a resume's
  weights are never overwritten by the Wan seed.
* ``save_ema`` writes the EMA state and its plain model-format state dict.
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig
from safetensors.torch import load_file

STEP_SNAPSHOT_KEEP = 5


def _atomic_save(obj, path: Path) -> None:
    """Save ``obj`` to ``path`` via a ``.tmp`` rename, so a kill mid-write never leaves a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_checkpoint(
    ckpt_dir: Path,
    name: str,
    model,
    optim,
    step: int,
    run_id,
    schedule_offset: int = 0,
    with_optim: bool = True,
    require_finite: bool = False,
) -> bool:
    """Save the model and a metadata sidecar under ``ckpt_dir``.

    Writes ``<name>.pt`` (the raw ``model.state_dict()``) and ``<name>.train_state.pt`` (always
    ``{"step", "schedule_offset"}``; the optimizer, RNG state and wandb run id only under ``with_optim``).

    Args:
        ckpt_dir: Output directory; must already exist.
        name: Base file name (no suffix).
        model: The DDP-unwrapped model.
        optim: The optimizer; only read under ``with_optim``.
        step: Training step the checkpoint corresponds to.
        run_id: wandb run id to round-trip; only saved under ``with_optim``.
        schedule_offset: Training steps that occurred before this run started, persisted so
            ``maybe_resume`` keeps the LR schedule and the wandb axis continuous.
        with_optim: Embed what a full resume needs (optimizer, torch / cuda RNG state, wandb run id).
        require_finite: Refuse to write a non-finite model and leave any existing checkpoint intact, so
            a run that went NaN cannot overwrite its last resumable checkpoint.

    Returns:
        True if the checkpoint was written, False if ``require_finite`` rejected it.
    """
    sd = model.state_dict()
    if require_finite:
        bad = [k for k, v in sd.items() if torch.is_floating_point(v) and not torch.isfinite(v).all()]
        if bad:
            print(
                f"[checkpoint] REFUSING to save '{name}' at step {step}: {len(bad)}/{len(sd)} tensors "
                f"non-finite (e.g. {bad[:3]}). Existing checkpoint left intact.",
                flush=True,
            )
            return False

    _atomic_save(sd, ckpt_dir / f"{name}.pt")
    payload: dict = {"step": int(step), "schedule_offset": int(schedule_offset)}
    if with_optim:
        payload.update(
            {
                "optimizer": optim.state_dict(),
                "wandb_run_id": run_id,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            }
        )

    _atomic_save(payload, ckpt_dir / f"{name}.train_state.pt")
    return True


def prune_step_snapshots(ckpt_dir: Path, keep: int = STEP_SNAPSHOT_KEEP) -> None:
    """Keep only the ``keep`` most recent ``step_NNNNNNN.pt`` snapshots and their sidecars.

    ``latest.pt`` is never touched.
    """
    snaps = sorted(p for p in ckpt_dir.glob("step_*.pt") if not p.name.endswith(".train_state.pt"))
    if len(snaps) <= keep:
        return

    for p in snaps[:-keep]:
        p.unlink(missing_ok=True)
        p.with_name(p.stem + ".train_state.pt").unlink(missing_ok=True)


def resolve_resume_ckpt(rp: str | Path | None) -> Path | None:
    """Resolve a ``checkpoint_paths.resume`` value to an existing ``.pt`` path.

    Args:
        rp: A Hydra run directory (uses ``<rp>/checkpoints/latest.pt``), a
            direct ``.pt`` path, or a path stem to which ``.pt`` is appended.
            ``None`` / empty -> returns ``None``.

    Returns:
        The resolved ``.pt`` path, or ``None`` if ``rp`` is empty.

    Raises:
        FileNotFoundError: When ``rp`` resolves to a missing file.
    """
    if not rp:
        return None

    rp = Path(rp)
    rp_pt = rp if rp.suffix == ".pt" else rp.with_suffix(".pt")
    cand = rp / "checkpoints" / "latest.pt" if rp.is_dir() else rp_pt
    if not cand.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {cand}")

    return cand


def maybe_load_pretrained_wan(cfg: DictConfig, model, is_main: bool) -> None:
    """Seed ``model`` from a Wan2.1 safetensors checkpoint if configured.

    No-op when ``checkpoint_paths.pretrained_wan`` is unset, or when ``checkpoint_paths.resume`` is set
    (the resume checkpoint already carries trained weights).

    Call it on the CPU-resident model before ``.to(device, dtype)``: ``load_wan_state_dict`` uses
    ``assign=True`` and would otherwise drag tensors between CPU and GPU at different dtypes.

    Args:
        cfg: Hydra config. Reads ``checkpoint_paths.pretrained_wan`` and ``checkpoint_paths.resume``.
        model: The freshly built model, on CPU.
        is_main: Print the per-prefix load report.
    """
    cp = cfg.get("checkpoint_paths", None)
    wan_path = cp.get("pretrained_wan", None) if cp is not None else None
    if not wan_path:
        return

    if cp is not None and cp.get("resume", None):
        if is_main:
            print("skipping pretrained_wan because checkpoint_paths.resume is set")

        return

    wan_path = Path(wan_path)
    assert wan_path.exists(), f"pretrained_wan checkpoint not found: {wan_path}"

    if is_main:
        print(f"loading Wan pretrained from {wan_path}")

    wan_sd = load_file(str(wan_path))
    report = model.load_wan_state_dict(wan_sd, verbose=is_main)
    assert not report["unexpected"], report["unexpected"]


def maybe_resume(cfg: DictConfig, model, optim) -> tuple[int, object, int]:
    """Resume the model and, when the sidecar carries them, the optimizer, RNG state and wandb id.

    A full resume (sidecar saved with ``with_optim=True``) restores the optimizer and continues at
    ``saved_step + 1``. A warm resume (a step snapshot's minimal sidecar) restarts the loop at 1 with a
    fresh optimizer and returns ``saved_step`` as the schedule offset, so the LR schedule and the wandb
    axis track the model's true step.

    Args:
        cfg: Hydra config. Reads ``checkpoint_paths.{resume, schedule_offset}``.
        model: The model whose weights are loaded (``strict=True``).
        optim: Optimizer to restore when the sidecar carries its state.

    Returns:
        ``(start_step, wandb_run_id, schedule_offset)``: the next training step (1 when not resuming or
        warm-resuming), the wandb id to continue or None, and the offset the LR schedule should apply.
    """
    cp = cfg.get("checkpoint_paths", None)
    rp = cp.get("resume", None) if cp is not None else None
    cli_offset = int(cp.get("schedule_offset", 0)) if cp is not None else 0
    ckpt = resolve_resume_ckpt(rp)
    if ckpt is None:
        return 1, None, 0

    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    state_path = ckpt.with_name(ckpt.stem + ".train_state.pt")

    if not state_path.exists():
        print(f"WARM-resumed from {ckpt} (no sidecar found, schedule_offset={cli_offset})")
        return 1, None, cli_offset

    st = torch.load(state_path, map_location="cpu")
    saved_step = int(st["step"])
    schedule_offset = int(st.get("schedule_offset", cli_offset))

    if "optimizer" in st:
        optim.load_state_dict(st["optimizer"])

        # RNG restore is best-effort: the checkpoint may come from a run with another number of GPUs.
        try:
            torch.set_rng_state(st["torch_rng"])
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        except Exception:
            pass

        start_step = saved_step + 1
        print(f"RESUMED from {ckpt} at step {saved_step} (schedule_offset={schedule_offset})")
        return start_step, st.get("wandb_run_id"), schedule_offset

    # Metadata-only sidecar (a step snapshot): the saved step becomes the schedule offset.
    print(f"WARM-resumed from {ckpt} (sidecar metadata only, schedule_offset={saved_step})")
    return 1, None, saved_step


def save_ema(ema, ckpt_dir: Path) -> None:
    """Write the EMA state (``ema_latest.pt``, for resume) and its model-format state dict (``latest.ema.pt``)."""
    torch.save(ema.state_dict(), ckpt_dir / "ema_latest.pt")
    torch.save(ema.ema_model.state_dict(), ckpt_dir / "latest.ema.pt")
