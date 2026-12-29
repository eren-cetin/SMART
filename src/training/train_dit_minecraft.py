"""Train the Minecraft DiT: MilliVid's DiT refining the draft of a frozen slot memory.

The DiT's backbone, objective, optimizer, LR schedule and action conditioning are MilliVid's,
unchanged. This module adds the memory:

    1. load a full latent window (``data.clip_frames: null``);
    2. draw one boundary ``s`` per batch, uniform over ``[W, window - G]``;
    3. prefill the frozen memory with ground-truth frames ``[0, s)`` and take a write-free,
       pose-queried read of ``[s, s + G)``, which needs only the camera trajectory, so those frames
       need not exist yet;
    4. hand the DiT a ``[ W clean context | G noised generation ]`` clip where the generation frames
       carry that draft in their ``cond`` channels and the trust ``1 - tau`` in their mask channel.

The memory is frozen and lives outside the DDP wrapper; the checkpoint is the DiT alone (the memory
is given by ``model.memory_ckpt``). The warm start zeroes ``patchify.weight[:, latent_channels:]``,
so at initialization the widened model reproduces the pretrained one.

Usage:
    python -m src.training.train_dit_minecraft --config-name minecraft/dit
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import hydra
import torch
import wandb
from omegaconf import DictConfig

import src.configuration.resolvers as resolvers  # noqa: F401 -- registers OmegaConf resolvers
from src.data import build_world_dataloaders
from src.diffusion.noise_schedule import build_noise_schedule
from src.diffusion.timesteps import sample_t
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit
from src.model.dit.memory_cond import conf_to_tau
from src.model.memory.frozen import draft_chunk, load_frozen_memory, resolve_conf_calibration
from src.training.inputs import MILLIVID_TOKEN_BUDGET, sample_start, scene_batch, stage_b_inputs
from src.training.millivid_optim import build_millivid_optimizer, millivid_lr_factor
from src.training.nan_guard import NanGuard, skip_nonfinite
from src.training.noising import (
    add_v_stats,
    apply_ctx_noise,
    apply_stale_context,
    augment_draft,
    build_noisy_clip,
)
from src.training.runtime.model_checkpoint import maybe_resume
from src.training.runtime.optimizer_prep import param_breakdown
from src.training.runtime.run import (
    Batches,
    LrPlan,
    build_ema,
    close_run,
    guarded_eval,
    log_eval,
    master_dtype,
    open_run,
    reduce_max,
    reduce_means,
    restores_train_mode,
    resume_stream_seed,
    save_latest,
    save_step,
    sigterm_flag,
    wrap_ddp,
)
from src.training.runtime.wandb import build_wandb
from src.utils.ddp import is_dist, maybe_barrier, unwrap


@dataclass(frozen=True)
class DraftSetup:
    """How the frozen memory's draft is read, labelled and corrupted; resolved once from the config.

    Attributes:
        num_ctx: Clean context frames ``W``.
        num_gen: Generation frames ``G``.
        use_conf: Whether the memory's confidence is read (``model.conf_cond.enabled``).
        conf_label: ``model.conf_cond.label``; ``"none"`` withholds the trust label from the DiT.
        conf_alpha: Calibration of the confidence-to-tau map.
        conf_floor: Its error floor.
        ssm_use_chunk: Read the draft with the memory's parallel chunk kernel (``model.ssm_use_chunk``).
        cc: The ``model.conf_cond`` config block.
        ctx_noise: ``model.ctx_noise`` when enabled, else None.
    """

    num_ctx: int
    num_gen: int
    use_conf: bool
    conf_label: str
    conf_alpha: float
    conf_floor: float
    ssm_use_chunk: bool
    cc: DictConfig | None
    ctx_noise: DictConfig | None

    @classmethod
    def read(cls, cfg: DictConfig) -> DraftSetup:
        """Resolve the setup from ``cfg.model``."""
        cc = cfg.model.get("conf_cond", None)
        use_conf = bool(cc.get("enabled", False)) if cc is not None else False
        conf_alpha_eff, conf_floor_eff = resolve_conf_calibration(cfg.model) if use_conf else (0.0, 0.0)
        cn_cfg = cfg.model.get("ctx_noise", None)

        return cls(
            num_ctx=int(cfg.model.num_context_frames),
            num_gen=int(cfg.model.num_gen_frames),
            use_conf=use_conf,
            conf_label=str(cc.get("label", "tau")) if cc is not None else "none",
            conf_alpha=conf_alpha_eff,
            conf_floor=conf_floor_eff,
            ssm_use_chunk=bool(cfg.model.get("ssm_use_chunk", True)),
            cc=cc,
            ctx_noise=cn_cfg if (cn_cfg is not None and bool(cn_cfg.get("enabled", False))) else None,
        )


@restores_train_mode
@torch.no_grad()
def evaluate(model, ssm, ds, cfg, device, dtype, prefix: str = "eval", n_scenes: int | None = None) -> dict:
    """Score single-pass denoising against the draft it conditions on.

    Per scene, at a seeded boundary and a seeded noise level (so the curve is comparable across training
    steps): one DiT forward, reparameterized to ``x0`` through the run's schedule. Reports ``psnr_x0``
    (the model), ``psnr_draft`` (the memory alone), ``dit_gain_db`` (what the DiT adds) and
    ``psnr_ctx_copy`` (copying the last context frame forward, the do-nothing floor); and the
    blank-context scores ``psnr_x0_blank`` / ``psnr_x0_blank_null`` / ``mem_gain_db``.

    Args:
        model: The (unwrapped) :class:`MilliVidDiTI2V`.
        ssm: The frozen memory.
        ds: Eval dataset (per-scene indexed).
        cfg: Hydra config.
        device: Target device.
        dtype: Compute dtype.
        prefix: Wandb metric prefix.
        n_scenes: Cap on scenes scored.

    Returns:
        The wandb-ready scalar dict.
    """
    model.eval()
    schedule = build_noise_schedule(cfg.train.get("noise_schedule", None))
    setup = DraftSetup.read(cfg)
    num_ctx, num_gen, cc = setup.num_ctx, setup.num_gen, setup.cc
    n = len(ds) if n_scenes is None else min(len(ds), n_scenes)

    sums = dict.fromkeys(("mse", "draft", "ctx", "tau", "blank", "blank_null"), 0.0)
    count = 0
    for si in range(n):
        latents, actions, c2w_norm, K = stage_b_inputs(scene_batch(ds[si]), device, dtype)
        B, window = latents.shape[:2]

        gen = torch.Generator(device=device).manual_seed(1_000_000 + si)
        s = sample_start(window, num_ctx, num_gen, device, generator=gen)
        clip = latents[:, s - num_ctx : s + num_gen]
        act = actions[:, s - num_ctx : s + num_gen]
        gt = clip[:, num_ctx:].float()

        with torch.autocast("cuda", dtype=dtype):
            coarse, conf = draft_chunk(
                ssm, latents, c2w_norm, K, s, num_gen, setup.use_conf, setup.ssm_use_chunk
            )

        trust = None
        if setup.use_conf and conf is not None and setup.conf_label != "none":
            tau = conf_to_tau(conf, setup.conf_alpha, float(cc.get("tau_max", 0.8)), setup.conf_floor)
            trust = (1.0 - tau).clamp(0.0, 1.0)
            sums["tau"] += float(tau.mean())

        t_gen = sample_t(B, 1, device, cfg.train.t_sampling, generator=gen)
        noisy, _target, t_frame = build_noisy_clip(clip, t_gen, schedule, generator=gen, num_gen=num_gen)

        with torch.autocast("cuda", dtype=dtype):
            v_pred = model(clip, noisy.to(dtype), t_gen, act, coarse=coarse.to(dtype), trust=trust)

        x0 = schedule.to_x0(noisy.float(), v_pred.float(), t_frame)
        sums["mse"] += float((x0 - gt).pow(2).mean())
        sums["draft"] += float((coarse.float() - gt).pow(2).mean())
        sums["ctx"] += float((clip[:, num_ctx - 1 : num_ctx].float() - gt).pow(2).mean())

        # Memory-use check: blank the context window (t = 1) so the draft is the only source, then score
        # the real draft against the trained null draft; `mem_gain_db` is the difference.
        blanked = clip.clone()
        t_blank = torch.ones(B, num_ctx, device=device)
        blanked[:, :num_ctx] = torch.empty(
            blanked[:, :num_ctx].shape, device=device, dtype=torch.float32
        ).normal_(generator=gen).to(clip.dtype)  # fmt: skip
        null = torch.empty(coarse.shape, device=device, dtype=torch.float32).normal_(generator=gen)
        zero_trust = torch.zeros(B, num_gen, *coarse.shape[-2:], device=device)
        for key, co, tr in (("blank", coarse, trust), ("blank_null", null.to(coarse.dtype), zero_trust)):
            with torch.autocast("cuda", dtype=dtype):
                vb = model(blanked, noisy.to(dtype), t_gen, act, coarse=co.to(dtype), trust=tr, t_ctx=t_blank)
            sums[key] += float((schedule.to_x0(noisy.float(), vb.float(), t_frame) - gt).pow(2).mean())
        count += 1

    model.train()
    log = {
        f"{prefix}/psnr_x0": psnr_from_mse(sums["mse"] / max(1, count)),
        f"{prefix}/psnr_draft": psnr_from_mse(sums["draft"] / max(1, count)),
        f"{prefix}/psnr_ctx_copy": psnr_from_mse(sums["ctx"] / max(1, count)),
    }
    log[f"{prefix}/dit_gain_db"] = log[f"{prefix}/psnr_x0"] - log[f"{prefix}/psnr_draft"]
    log[f"{prefix}/psnr_x0_blank"] = psnr_from_mse(sums["blank"] / max(1, count))
    log[f"{prefix}/psnr_x0_blank_null"] = psnr_from_mse(sums["blank_null"] / max(1, count))
    log[f"{prefix}/mem_gain_db"] = log[f"{prefix}/psnr_x0_blank"] - log[f"{prefix}/psnr_x0_blank_null"]
    if sums["tau"] > 0:
        log[f"{prefix}/tau_mean"] = sums["tau"] / max(1, count)
    return log


# Interval sums: plain sums for the per-step scalars, raw sums with their element counts for the
# noise-level bins, so the log block can sum-all_reduce one vector and divide by the counts. `n` counts
# micro-batches, `n_opt` optimizer steps.
_RUN_KEYS = (
    "loss", "gnorm", "gnorm_max", "mse_x0", "mse_draft", "mse_draft_aug", "v_ratio", "tau",
    "s_mean", "v_lo", "n_lo", "v_mid", "n_mid", "v_hi", "n_hi", "n", "n_opt", "ctx_t", "stale_d",
)  # fmt: skip


def train_step(
    model, ssm, batch: dict, window: int, setup: DraftSetup, schedule, t_sampling_cfg, device, dtype
) -> tuple[torch.Tensor, dict]:
    """Run one micro-batch: draw the boundary, read the frozen memory's draft, denoise the clip.

    Returns:
        ``(loss, tensors)``: the target MSE over the generation frames, and what the step statistics and
        the non-finite dump read (``latents`` is the ``[W | G]`` clip, ``coarse_raw`` the draft before
        its augmentation; ``s``, ``tau``, ``ctx_t`` and ``stale_d`` are floats).
    """
    num_ctx, num_gen, cc, ctx_noise = setup.num_ctx, setup.num_gen, setup.cc, setup.ctx_noise
    latents, actions, c2w_norm, K = stage_b_inputs(batch, device, dtype)
    B = latents.shape[0]

    # One boundary per batch, drawn per rank (the rank-offset seed): each optimizer step then sees
    # `accum` x world_size horizons instead of 1, which lowers the update variance. The cost: DDP
    # syncs at backward, so a step takes as long as the rank with the longest prefill.
    s = sample_start(window, num_ctx, num_gen, device)
    stale = 0.0
    if ctx_noise is not None and float(ctx_noise.get("p_stale", 0.0)) > 0:
        clip, act, stale_d = apply_stale_context(latents, actions, s, num_ctx, num_gen, ctx_noise)
        stale = float(stale_d.float().mean())
    else:
        clip = latents[:, s - num_ctx : s + num_gen]
        act = actions[:, s - num_ctx : s + num_gen]

    # The draft, outside the DDP forward and under no_grad (the memory is frozen).
    with torch.autocast("cuda", dtype=dtype):
        coarse, conf = draft_chunk(ssm, latents, c2w_norm, K, s, num_gen, setup.use_conf, setup.ssm_use_chunk)

    # Keep the uncorrupted read: `psnr_draft` reports the memory's own quality, not that of the
    # augmented draft.
    coarse_raw = coarse
    trust = None
    tau_mean = 0.0
    if setup.use_conf and conf is not None:
        tau = conf_to_tau(conf, setup.conf_alpha, float(cc.get("tau_max", 0.8)), setup.conf_floor)
        coarse, tau = augment_draft(coarse, tau, cc)
        tau_mean = float(tau.mean())
        # Under label "none" the draft is still corrupted; only the label is withheld.
        if setup.conf_label != "none":
            trust = (1.0 - tau).clamp(0.0, 1.0)

    t_ctx = None
    ctx_t = 0.0
    if ctx_noise is not None:
        clip, t_ctx = apply_ctx_noise(clip, num_ctx, schedule, ctx_noise)
        ctx_t = 0.0 if t_ctx is None else float(t_ctx.mean())

    t_gen = sample_t(B, 1, device, t_sampling_cfg)  # (B, 1), uniform; the schedule shapes the SNR
    noisy_gen, v_target, t_frame = build_noisy_clip(clip, t_gen, schedule, num_gen=num_gen)

    with torch.autocast("cuda", dtype=dtype):
        v_pred = model(
            clip,
            noisy_gen.to(dtype),
            t_gen,
            act,
            coarse=coarse.to(dtype),
            trust=trust,
            t_ctx=t_ctx,
        )
        loss = (v_pred.float() - v_target.float()).pow(2).mean()

    tensors = {
        "latents": clip,
        "noisy_gen": noisy_gen,
        "coarse": coarse,
        "coarse_raw": coarse_raw,
        "t_gen": t_gen,
        "v_target": v_target,
        "v_pred": v_pred,
        "t_frame": t_frame,
        "s": float(s),
        "tau": tau_mean,
        "ctx_t": ctx_t,
        "stale_d": stale,
    }

    return loss, tensors


def _add_step_stats(running: dict, tensors: dict, schedule, num_ctx: int) -> None:
    """Add one micro-batch's statistics to the interval sums."""
    running["s_mean"] += tensors["s"]
    running["n"] += 1
    for key in ("tau", "ctx_t", "stale_d"):
        running[key] += tensors[key]

    add_v_stats(running, tensors, schedule, num_ctx)
    with torch.no_grad():
        gt = tensors["latents"][:, num_ctx:].float()
        running["mse_draft"] += float((tensors["coarse_raw"].float() - gt).pow(2).mean())
        running["mse_draft_aug"] += float((tensors["coarse"].float() - gt).pow(2).mean())


def _scheduled_eval(model, ssm, eval_ds, train_ds, cfg: DictConfig, device, dtype) -> dict:
    """Score the eval scenes and four train scenes (``eval_train/*``); return the merged log."""
    elog = evaluate(model, ssm, eval_ds, cfg, device, dtype)
    elog.update(evaluate(model, ssm, train_ds, cfg, device, dtype, prefix="eval_train", n_scenes=4))

    return elog


def _in_eval_line(key: str, value) -> bool:  # noqa: ARG001 -- log_eval's filter signature
    """Keep the PSNRs and gains of both scene sets in the printed eval line."""
    return "psnr" in key or "gain" in key


@hydra.main(version_base=None, config_path="../../configs", config_name="minecraft/dit")
def main(cfg: DictConfig):
    """Train the Minecraft DiT on MilliVid-encoded LoopCraft.

    Hydra entry point. DDP-aware (no-op outside torchrun), resume-friendly (SIGTERM saves ``latest.pt``).
    Only the DiT is checkpointed; the memory is pinned by ``model.memory_ckpt``.
    """
    run = open_run(cfg, "dit_minecraft", rank_seed=True)
    device, dtype, is_main = run.device, run.dtype, run.is_main

    setup = DraftSetup.read(cfg)
    num_ctx, num_gen, cc = setup.num_ctx, setup.num_gen, setup.cc

    model = build_dit(cfg, arch=str(cfg.model.get("arch", "minecraft_dit")))
    model = model.to(device, master_dtype(run))
    model.gradient_checkpointing = bool(cfg.train.get("gradient_checkpointing", False))

    # The memory stays in the compute dtype even under fp32 master params: it has no optimizer state to
    # protect, and its camera math casts to fp32 where it matters.
    ssm = load_frozen_memory(cfg, device, dtype)

    schedule = build_noise_schedule(cfg.train.get("noise_schedule", None))
    n_params = param_breakdown(model)
    if is_main:
        brk = ", ".join(f"{k}={v / 1e6:.2f}" for k, v in n_params.items())
        n_ssm = sum(p.numel() for p in ssm.parameters())
        print(f"world_size={run.world} rank={run.rank} local_rank={run.local_rank} DiT params (M): {brk}")
        print(f"[dit_minecraft] frozen memory {n_ssm / 1e6:.2f}M from {cfg.model.memory_ckpt}")
        print(f"[dit_minecraft] noise schedule: {schedule}")
        print(
            f"[dit_minecraft] geometry W={num_ctx} gen={num_gen} -> {(num_ctx + num_gen) * unwrap(model).ppf} "
            f"tokens/forward (MilliVid's budget is {MILLIVID_TOKEN_BUDGET}), "
            f"supervised {num_gen * unwrap(model).ppf}"
        )
        if setup.use_conf:
            print(
                f"[dit_minecraft] conf_cond label={setup.conf_label} conf_alpha={setup.conf_alpha} "
                f"conf_floor={setup.conf_floor} tau_max={float(cc.get('tau_max', 0.8))} "
                f"p_stream={float(cc.get('p_stream', 0.0))} p_frame={float(cc.get('p_frame', 0.0))} "
                f"p_cell={float(cc.get('p_cell', 0.0))}"
            )

    train_loader, train_ds, eval_ds = build_world_dataloaders(
        cfg.data, resume_stream_seed(run), int(cfg.train.batch_size)
    )
    eval_ds = train_ds if cfg.data.get("max_shards", None) is not None else eval_ds
    window = int(train_ds.num_frames)
    assert cfg.data.get("clip_frames", None) is None, (
        "the Minecraft DiT needs the full window so `s` can range over it; set data.clip_frames=null"
    )
    if is_main:
        print(
            f"streaming train (eval-slice={len(train_ds)}) eval scenes={len(eval_ds)}\t"
            f"window {window} frames\ts ~ U[{num_ctx}, {window - num_gen}]"
        )

    optim = build_millivid_optimizer(unwrap(model), cfg, is_main=is_main)
    max_steps = int(cfg.train.max_steps)
    lr_mode = str(cfg.train.get("lr_schedule", "warmup_flat"))
    assert lr_mode in ("warmup_flat", "cosine"), (
        f"train.lr_schedule must be 'warmup_flat' | 'cosine', got {lr_mode!r}"
    )

    start_step, resume_run_id, schedule_offset = maybe_resume(cfg, model, optim)
    lr_plan = LrPlan.read(cfg, optim, start_step, schedule_offset, lr_min_optional=True)
    wandb_step_offset = schedule_offset

    ema = build_ema(run, model)

    # Only the DiT is wrapped: a plain static graph, every parameter reached on every step.
    model = wrap_ddp(run, model, find_unused_parameters=False)
    run_id = build_wandb(cfg, unwrap(model), run.out_dir, resume_run_id, is_main, n_params=n_params)
    stop = sigterm_flag()

    save_steps = int(cfg.logger.save_steps)
    t_sampling_cfg = cfg.train.t_sampling
    grad_clip = float(cfg.train.get("grad_clip", 1.0))
    accum = max(1, int(cfg.train.get("grad_accum_steps", 1)))
    model.train()
    batches = Batches(train_loader)
    t_log = time.time()
    running = dict.fromkeys(_RUN_KEYS, 0.0)
    guard = NanGuard(max_consecutive=int(cfg.train.get("nan_max_consecutive", 10)))
    saved = {"run_id": run_id, "schedule_offset": schedule_offset, "ema": ema, "require_finite": True}

    for step in range(start_step, max_steps + 1):
        if stop[0]:
            if is_main:
                print(f"SIGTERM at step {step} -- saving latest (state @ step {step - 1})")
                save_latest(run, model, optim, step - 1, **saved)

            maybe_barrier()
            break

        if lr_mode == "warmup_flat":
            lr = lr_plan.apply(optim, millivid_lr_factor(step + schedule_offset, lr_plan.warmup))
        else:
            lr = lr_plan.set(optim, step)

        # Gradient accumulation: `accum` independent microbatches per optimizer step, each with its own
        # batch, boundary `s` and `t`.
        optim.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(accum):
            batch = batches.next()
            # DDP all-reduces gradients in backward, so every microstep but the last runs under no_sync.
            sync = contextlib.nullcontext() if (micro == accum - 1 or not is_dist()) else model.no_sync()
            with sync:
                loss, tensors = train_step(
                    model, ssm, batch, window, setup, schedule, t_sampling_cfg, device, dtype
                )
                # 1/accum: the accumulated gradient is the mean over microbatches, so its norm (and
                # therefore grad_clip) stays on the scale of accum 1.
                (loss / accum).backward()

            loss_acc += loss.detach().float()
            _add_step_stats(running, tensors, schedule, num_ctx)

        loss = loss_acc / accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        dump = {"clip": tensors["latents"]}
        dump |= {k: tensors[k] for k in ("noisy_gen", "coarse", "t_gen", "v_target")}
        if skip_nonfinite(
            guard, step, loss, gnorm, unwrap(model), optim, dump, batch, device, abort_note="aborting"
        ):
            continue

        optim.step()
        if ema is not None:
            ema.update()

        running["loss"] += float(loss.detach())
        running["gnorm"] += float(gnorm)
        running["gnorm_max"] = max(running["gnorm_max"], float(gnorm))
        running["n_opt"] += 1

        if step % int(cfg.logger.log_interval) == 0:
            dt = time.time() - t_log
            keys = (
                "loss", "gnorm", "mse_x0", "mse_draft", "mse_draft_aug", "v_ratio", "tau", "s_mean",
                "ctx_t", "stale_d", "v_lo", "v_mid", "v_hi",
            )  # fmt: skip
            cnts = ("n_opt", "n_opt", "n", "n", "n", "n", "n", "n", "n", "n", "n_lo", "n_mid", "n_hi")
            vals = reduce_means(running, keys, cnts, device)
            gmax = reduce_max(running["gnorm_max"], device)

            log = {
                "train/loss": vals["loss"],
                "train/grad_norm": vals["gnorm"],
                "train/grad_norm_max": gmax,
                "train/steps_skipped": float(guard.n_skipped),
                "train/psnr_x0": psnr_from_mse(max(vals["mse_x0"], 1e-12)),
                "train/psnr_draft": psnr_from_mse(max(vals["mse_draft"], 1e-12)),
                "train/psnr_draft_aug": psnr_from_mse(max(vals["mse_draft_aug"], 1e-12)),
                "train/loss_t_lo": vals["v_lo"],
                "train/loss_t_mid": vals["v_mid"],
                "train/loss_t_hi": vals["v_hi"],
                "train/v_std_ratio": vals["v_ratio"],
                "train/s_mean": vals["s_mean"],
                "train/stale_d": vals["stale_d"],
                "train/lr": lr,
                "train/steps_per_sec": int(cfg.logger.log_interval) / max(dt, 1e-6),
                "train/step": step + wandb_step_offset,
            }
            # What the DiT adds over the uncorrupted draft. Early in training the draft is inert (see
            # the module docstring), so a positive gain then means the warm-started DiT beats the memory
            # from its context window alone, not that the draft helped.
            log["train/dit_gain_db"] = log["train/psnr_x0"] - log["train/psnr_draft"]
            if vals["tau"] > 0:
                log["train/tau_mean"] = vals["tau"]

            if is_main:
                wandb.log(log, step=step + wandb_step_offset)
                print(
                    f"step {step:6d} | loss {log['train/loss']:.4f} "
                    f"| psnr_x0 {log['train/psnr_x0']:.2f} | draft {log['train/psnr_draft']:.2f} "
                    f"| gain {log['train/dit_gain_db']:+.2f}dB "
                    f"| gnorm {log['train/grad_norm']:.2f}/{log['train/grad_norm_max']:.2f} "
                    f"| s {vals['s_mean']:.0f} | lr {lr:.2e} | {log['train/steps_per_sec']:.2f} it/s"
                    + (f" | SKIPPED {guard.n_skipped}" if guard.n_skipped else "")
                )

            running = dict.fromkeys(_RUN_KEYS, 0.0)
            t_log = time.time()

        if save_steps and step % save_steps == 0:
            if is_main:
                save_step(run, model, optim, step, **saved, gate_on_latest=True)

            maybe_barrier()

        if step % int(cfg.evaluate.every_steps) == 0:
            torch.cuda.empty_cache()
            if is_main:
                eval_args = (unwrap(model), ssm, eval_ds, train_ds, cfg, device, dtype)
                elog = guarded_eval(_scheduled_eval, *eval_args)
                torch.cuda.empty_cache()
                if elog is not None:
                    log_eval(elog, step, step + wandb_step_offset, shown=_in_eval_line)

            maybe_barrier()

    if is_main and not stop[0]:
        save_latest(run, model, optim, max_steps, **saved)

    close_run(run, stopped=stop[0])


if __name__ == "__main__":
    main()
