"""The run plumbing the trainers share.

A trainer's ``main()`` calls these functions in order around what is its own: the model, the loss step,
the logged statistics and the eval. Where the trainers behave differently the difference is an explicit
argument.
"""

from __future__ import annotations

import copy
import functools
import signal
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import wandb
from ema_pytorch import EMA
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import distributed as dist

from src.training.runtime.io_logging import tee_stdio_to_log_file
from src.training.runtime.lr_schedule import cosine_warmup, schedule_factor
from src.training.runtime.model_checkpoint import prune_step_snapshots, save_checkpoint, save_ema
from src.utils.ddp import ddp_setup, is_dist, maybe_barrier, unwrap


@dataclass
class Run:
    """What opening a run fixes for the rest of ``main()``.

    Attributes:
        cfg: The resolved Hydra config.
        tag: The trainer's log prefix (``[tag] ...``).
        out_dir: The Hydra run directory.
        ckpt_dir: ``out_dir / "checkpoints"``.
        rank: Global rank (0 outside torchrun).
        local_rank: Rank on this node, the GPU index.
        world: Number of ranks.
        is_main: Whether this is rank 0, the one that logs, saves and evaluates.
        device: This rank's device.
        dtype: The autocast dtype.
    """

    cfg: DictConfig
    tag: str
    out_dir: Path
    ckpt_dir: Path
    rank: int
    local_rank: int
    world: int
    is_main: bool
    device: torch.device
    dtype: torch.dtype = torch.bfloat16


def open_run(cfg: DictConfig, tag: str, *, rank_seed: bool) -> Run:
    """Resolve the config, create the run directories, tee stdout, set up DDP and seed torch.

    Args:
        cfg: The Hydra config; resolved in place.
        tag: The trainer's log prefix.
        rank_seed: Seed with ``cfg.seed + rank`` so the ranks draw different noise; False seeds every rank
            alike.

    Returns:
        The opened run.
    """
    OmegaConf.resolve(cfg)
    out_dir = Path(HydraConfig.get().run.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)
    tee_stdio_to_log_file(out_dir, HydraConfig.get().job.name)
    rank, local_rank, world, is_main, device = ddp_setup()
    torch.manual_seed(cfg.seed + rank if rank_seed else cfg.seed)

    return Run(cfg, tag, out_dir, out_dir / "checkpoints", rank, local_rank, world, is_main, device)


def master_dtype(run: Run) -> torch.dtype:
    """Return the dtype of the stored weights: fp32 under ``train.param_dtype: fp32``, else the run's.

    bf16 weights freeze updates smaller than their ULP (e.g. the Adam step of a norm gain at 1.0); fp32
    master weights under the bf16 autocast are standard AMP.
    """
    return torch.float32 if str(run.cfg.train.get("param_dtype", "bf16")) == "fp32" else run.dtype


def place_model(run: Run, model):
    """Move the model to the run's device in its ``master_dtype`` and say so when that is fp32."""
    param_dtype = master_dtype(run)
    model = model.to(run.device, param_dtype)
    if run.is_main and param_dtype == torch.float32:
        print(f"[{run.tag}] fp32 master params (bf16 autocast compute)")

    return model


def resume_stream_seed(run: Run) -> int:
    """Return the data-stream seed: ``cfg.seed`` plus the step of the checkpoint being resumed.

    The webdataset pipeline is a pure function of its seed and restarts from position 0 with every process,
    so without the offset a resumed run replays the same samples from the top. The main rank prints the
    offset seed.
    """
    cfg = run.cfg
    ts_path = run.ckpt_dir / "latest.train_state.pt"
    stream_seed = int(cfg.seed)
    if cp_resume := (cfg.get("checkpoint_paths", None) or {}).get("resume", None):
        ts_path = Path(str(cp_resume)).with_name(Path(str(cp_resume)).stem + ".train_state.pt")
    if ts_path.is_file():
        stream_seed += int(torch.load(ts_path, map_location="cpu").get("step", 0))
        if run.is_main:
            print(f"[{run.tag}] data stream seed offset by resume step -> {stream_seed}")

    return stream_seed


def tag_no_weight_decay(run: Run, model) -> None:
    """Under ``train.no_wd_norms_biases``, exclude norm gains, modulation tables and biases from weight decay.

    Off by default: the extra optimizer group changes the group layout, so an optimizer state saved without
    it cannot be resumed.
    """
    if bool(run.cfg.train.get("no_wd_norms_biases", False)):
        n_tag = 0
        for pn, pp in unwrap(model).named_parameters():
            if "norm" in pn or pn.endswith((".modulation", ".bias")):
                pp._no_weight_decay = True
                n_tag += 1
        if run.is_main:
            print(f"[{run.tag}] weight decay excluded on {n_tag} norm/modulation/bias tensors")


@dataclass
class LrPlan:
    """The cosine-warmup schedule and its catch-up ramp after a resume.

    A full resume (``start_step > 1``) ramps from the restored optimizer's LR, a warm one (no optimizer in the
    sidecar) from ``lr_min``; ``schedule_offset`` shifts the schedule to the model's true step.
    """

    base_lr: float
    warmup: int
    max_steps: int
    lr_min_ratio: float
    start_step: int
    schedule_offset: int
    resume_start_ratio: float
    resume_ramp_steps: int

    @classmethod
    def read(
        cls, cfg: DictConfig, optim, start_step: int, schedule_offset: int, *, lr_min_optional: bool = False
    ) -> LrPlan:
        """Read the schedule from ``cfg.train`` and the ramp start from the (possibly restored) optimizer.

        Args:
            cfg: The run config.
            optim: The optimizer, after ``maybe_resume``.
            start_step: The first loop step.
            schedule_offset: The warm-start shift of the schedule.
            lr_min_optional: Let a missing ``train.lr_min`` default to ``train.lr`` (no decay) instead of
                raising.
        """
        base_lr = float(cfg.train.lr)
        lr_min = cfg.train.get("lr_min", base_lr) if lr_min_optional else cfg.train.lr_min
        lr_min_ratio = float(lr_min) / base_lr
        if start_step > 1:
            saved_lr = float(optim.param_groups[0]["lr"])  # "main" group, lr_mult=1.0
            resume_start_ratio = saved_lr / max(base_lr, 1e-30)
        elif schedule_offset > 0:
            resume_start_ratio = lr_min_ratio
        else:
            resume_start_ratio = 0.0

        return cls(
            base_lr=base_lr,
            warmup=int(cfg.train.lr_warmup_steps),
            max_steps=int(cfg.train.max_steps),
            lr_min_ratio=lr_min_ratio,
            start_step=start_step,
            schedule_offset=schedule_offset,
            resume_start_ratio=resume_start_ratio,
            resume_ramp_steps=int(cfg.train.get("resume_ramp_steps", 1000)),
        )

    def ramp_target(self) -> float:
        """Return the schedule factor the resume ramp ends on."""
        ramp_end_loop = self.start_step + self.resume_ramp_steps - 1

        return cosine_warmup(
            ramp_end_loop + self.schedule_offset, self.warmup, self.max_steps, self.lr_min_ratio
        )

    def announce(self, tag: str) -> None:
        """Print the resume ramp, when there is one."""
        if self.resume_start_ratio > 0:
            target_factor = self.ramp_target()
            print(
                f"[{tag}] resume LR ramp: "
                f"lr={self.resume_start_ratio * self.base_lr:.2e} -> {target_factor * self.base_lr:.2e} "
                f"over {self.resume_ramp_steps} loop steps "
                f"(schedule_offset={self.schedule_offset}, wandb_step_offset={self.schedule_offset})"
            )

    def set(self, optim, step: int) -> float:
        """Set every group's LR for ``step`` (times its ``lr_mult``); return the base group's LR."""
        sched_factor = schedule_factor(
            step,
            self.warmup,
            self.max_steps,
            self.lr_min_ratio,
            resume_start_step=self.start_step,
            resume_start_ratio=self.resume_start_ratio,
            resume_ramp_steps=self.resume_ramp_steps,
            schedule_offset=self.schedule_offset,
        )
        return self.apply(optim, sched_factor)

    def apply(self, optim, sched_factor: float) -> float:
        """Set every group's LR to ``base_lr * sched_factor`` (times its ``lr_mult``); return the base one."""
        lr = self.base_lr * sched_factor
        for g in optim.param_groups:
            g["lr"] = self.base_lr * sched_factor * float(g.get("lr_mult", 1.0))

        return lr


def build_ema(run: Run, model, *, ignore_prefixes: tuple[str, ...] = ()) -> EMA | None:
    """Build the EMA of the model on the main rank (``train.ema.enabled``) and restore ``ema_latest.pt``.

    The copy lives on the CPU in fp32: no GPU memory, and the ``(1 - beta)``-scale increments do not vanish
    as they would in bf16. Prints whether the state was restored or the copy is fresh.

    Args:
        run: The run.
        model: The model, before the DDP wrap.
        ignore_prefixes: Parameter-name prefixes the EMA leaves alone (a frozen memory).
    """
    ema = None
    ema_cfg = run.cfg.train.get("ema", None)
    if run.is_main and (ema_cfg is not None) and ema_cfg.get("enabled", False):
        ema_copy = copy.deepcopy(unwrap(model)).to("cpu", torch.float32)
        ema = EMA(
            unwrap(model),
            ema_model=ema_copy,
            beta=float(ema_cfg.get("decay", 0.9995)),
            update_after_step=int(ema_cfg.get("update_after_step", 0)),
            update_every=int(ema_cfg.get("update_every", 1)),
            include_online_model=False,
            allow_different_devices=True,
            coerce_dtype=True,
            ignore_startswith_names=set(ignore_prefixes),
        )

        ema_path = run.ckpt_dir / "ema_latest.pt"
        if ema_path.is_file():
            ema.load_state_dict(torch.load(ema_path, map_location="cpu"))
            print(f"[ema] restored EMA state (step {int(ema.step)}) from {ema_path}")
        else:
            print(f"[ema] fresh EMA copy, beta={float(ema.beta)}")

    return ema


def wrap_ddp(run: Run, model, *, find_unused_parameters: bool, static_graph: bool = False):
    """Wrap the model in DDP under torchrun; return it unchanged otherwise."""
    if is_dist():
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[run.local_rank],
            find_unused_parameters=find_unused_parameters,
            static_graph=static_graph,
        )

    return model


def sigterm_flag() -> list[bool]:
    """Install a SIGTERM handler that sets, and return, a one-element flag the loop checks every step."""
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))

    return stop


class Batches:
    """Endless batches from a finite loader: the iterator restarts when it runs out.

    Attributes:
        epoch: How many times the loader was restarted.
    """

    def __init__(self, loader):
        self.loader = loader
        self.epoch = 0
        self._it = iter(loader)

    def next(self):
        """Return the next batch, restarting the loader when it is exhausted."""
        try:
            return next(self._it)
        except StopIteration:
            self.epoch += 1
            self._it = iter(self.loader)
            return next(self._it)


def reduce_means(running: dict, keys: tuple[str, ...], counts: tuple[str, ...], device) -> dict[str, float]:
    """Return ``running[key] / running[count]`` per key, summed over the ranks first.

    One sum all-reduce over the value sums and their counts, then the division: bins whose count differs
    per rank reduce correctly, unlike an average of rank means. The summed counts are returned too, under
    their own names, for the callers that log a value only when its count is non-zero.
    """
    vec = torch.tensor(
        [running[k] for k in keys] + [running[c] for c in counts], device=device, dtype=torch.float32
    )
    if is_dist():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)

    nk = len(keys)
    means = {k: float(vec[i]) / max(float(vec[nk + i]), 1e-9) for i, k in enumerate(keys)}

    return means | {c: float(vec[nk + i]) for i, c in enumerate(counts)}


def reduce_avg(values: dict[str, float], device) -> dict[str, float]:
    """Return each value averaged over the ranks (in float32, as it is logged).

    The trainers that use it pass this rank's interval means, so a bin whose count differs per rank is
    weighted by rank, not by count; ``reduce_means`` is the count-weighted form.
    """
    vec = torch.tensor(list(values.values()), device=device, dtype=torch.float32)
    if is_dist():
        dist.all_reduce(vec, op=dist.ReduceOp.AVG)

    return dict(zip(values, vec.tolist(), strict=True))


def reduce_max(value: float, device) -> float:
    """Return the maximum of ``value`` over the ranks."""
    t = torch.tensor([value], device=device, dtype=torch.float32)
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)

    return float(t[0])


def save_latest(
    run: Run, model, optim, step: int, run_id, schedule_offset: int, ema, *, require_finite: bool
) -> None:
    """Write ``latest`` with the optimizer, and the EMA: the SIGTERM save and the end-of-run save."""
    save_checkpoint(
        run.ckpt_dir,
        "latest",
        unwrap(model),
        optim,
        step,
        run_id,
        require_finite=require_finite,
        schedule_offset=schedule_offset,
        with_optim=True,
    )
    if ema is not None:
        save_ema(ema, run.ckpt_dir)


def save_step(
    run: Run,
    model,
    optim,
    step: int,
    run_id,
    schedule_offset: int,
    ema,
    *,
    require_finite: bool,
    gate_on_latest: bool,
) -> None:
    """Run the periodic save: ``latest``, a ``step_NNNNNNN`` snapshot, the snapshot pruning and the EMA.

    Args:
        run: The run.
        model: The (possibly DDP-wrapped) model.
        optim: The optimizer.
        step: The training step.
        run_id: The wandb run id.
        schedule_offset: Training steps that occurred before this run started.
        ema: The EMA, or None.
        require_finite: Refuse to write a non-finite model (``save_checkpoint``).
        gate_on_latest: Skip the snapshot, the pruning and the EMA when ``latest`` was refused, so a
            rejected save leaves the whole on-disk history alone.
    """
    kwargs = {
        "model": unwrap(model),
        "optim": optim,
        "step": step,
        "run_id": run_id,
        "schedule_offset": schedule_offset,
    }
    wrote = save_checkpoint(run.ckpt_dir, "latest", with_optim=True, require_finite=require_finite, **kwargs)
    if wrote or not gate_on_latest:
        save_checkpoint(
            run.ckpt_dir, f"step_{step:07d}", with_optim=False, require_finite=require_finite, **kwargs
        )
        prune_step_snapshots(run.ckpt_dir, keep=run.cfg.logger.num_checkpoints_to_keep)
        if ema is not None:
            save_ema(ema, run.ckpt_dir)


def guarded_eval(eval_fn: Callable, *args, **kwargs):
    """Run a mid-training eval, ``eval_fn(*args, **kwargs)``; on any failure print the traceback, return None.

    An eval failure is not fatal to training: a crash here would repeat on every resume and stall the run.
    """
    try:
        return eval_fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 -- eval is diagnostic; never fatal to training
        traceback.print_exc()
        return None


def restores_train_mode(evaluate: Callable) -> Callable:
    """Decorate a trainer's ``evaluate(model, ...)``: the model is back in train mode also when it raises.

    :func:`guarded_eval` swallows eval exceptions, so an eval that raised between its ``model.eval()`` and
    its ``model.train()`` would leave the model in eval mode until a later eval finishes: no context noise,
    draft augmentation, guidance dropout or gradient checkpointing.
    """

    @functools.wraps(evaluate)
    def wrapped(model, *args, **kwargs):
        try:
            return evaluate(model, *args, **kwargs)
        finally:
            model.train()

    return wrapped


def scheduled_eval(evaluate, model, eval_ds, train_ds, cfg: DictConfig, device, dtype, step: int) -> dict:
    """Run a trainer's ``evaluate`` on the eval scenes and on four train scenes; return the merged log.

    The eval scenes get their videos every ``evaluate.viz_every_N_evals``-th eval. The train scenes
    (``eval_train/*``, no videos) separate the generalization gap from the metric.
    """
    viz_n = max(1, int(cfg.evaluate.get("viz_every_N_evals", 1)))
    enable_viz = (step // int(cfg.evaluate.every_steps)) % viz_n == 0
    elog, _ = evaluate(model, eval_ds, cfg, device, dtype, enable_viz=enable_viz)
    etlog, _ = evaluate(
        model,
        train_ds,
        cfg,
        device,
        dtype,
        enable_viz=False,
        prefix="eval_train",
        n_scenes=4,
    )
    elog.update(etlog)

    return elog


def _is_eval_psnr(key: str, value) -> bool:  # noqa: ARG001 -- the filter signature
    return key.startswith("eval/psnr")


def log_eval(
    elog: dict,
    step: int,
    wandb_step: int,
    *,
    shown: Callable[[str, object], bool] = _is_eval_psnr,
    digits: int = 2,
) -> None:
    """Log an eval to wandb and print the scalars ``shown(key, value)`` keeps (``eval/psnr*`` by default)."""
    wandb.log(elog, step=wandb_step)
    ev = " ".join(f"{k.split('/')[-1]}={v:.{digits}f}" for k, v in sorted(elog.items()) if shown(k, v))
    print(f"  [eval @ {step}] {ev}")


def close_run(run: Run, stopped: bool) -> None:
    """Say how the run ended and finish wandb (main rank), then tear the process group down."""
    if run.is_main:
        print("done" if not stopped else "exited (SIGTERM)")
        wandb.finish()

    maybe_barrier()
    if is_dist():
        dist.destroy_process_group()
