"""Finetune Wan-VAE on low-resolution frames (Memory Maze 64x64).

Wan-VAE was not trained on inputs as small as 64x64, so both halves of the autoencoder are refit on
maze frames. The run plumbing is shared with the other trainers; only the model and the loss differ.

Loss (see ``configs/maze/vae.yaml`` for the weights)::

    loss = lambda_l1 * L1(recon, target)        # both in [-1, 1]
         + lambda_lpips * LPIPS(recon, target)
         + lambda_kl * KL(mu, log_var)          # native space, per latent frame

Gradient checkpointing is refused (see ``main``): recomputation replays the forward and overruns the
in-place ``feat_cache`` counter (https://github.com/Wan-Video/Wan2.1/issues/430).

A saved checkpoint is a bare ``WanVAE_`` state dict, key-for-key identical to
``Wan2.1_VAE.pth``, so ``load_vae`` / ``_get_vae_encoder`` and the dataset encoder load it
unchanged.

Usage:
    python -m src.training.train_vae --config-name maze/vae
"""

from __future__ import annotations

import time

import hydra
import torch
import wandb
from einops import rearrange
from omegaconf import DictConfig
from torch import Tensor

import src.configuration.resolvers as resolvers  # noqa: F401 (registers OmegaConf resolvers)
from src.data import build_world_dataloaders
from src.metrics import compute_lpips, compute_psnr, compute_ssim
from src.metrics.psnr import psnr_from_mse
from src.model.vae.trainable import (
    VaeReconstructor,
    build_trainable_vae,
    kl_loss,
    latent_scale,
    vae_reconstruct,
)
from src.training.eval_pieces import video_log
from src.training.runtime.model_checkpoint import maybe_resume
from src.training.runtime.optimizer_prep import build_optimizer
from src.training.runtime.run import (
    Batches,
    LrPlan,
    close_run,
    guarded_eval,
    log_eval,
    open_run,
    reduce_avg,
    restores_train_mode,
    save_latest,
    save_step,
    sigterm_flag,
    wrap_ddp,
)
from src.training.runtime.wandb import build_wandb
from src.utils.ddp import maybe_barrier
from src.visualization.eval_videos import gt_pred_diff_videos

_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _batch_to_frames(batch: dict, device) -> Tensor:
    """Pull ``(B, T, 3, H, W)`` 0-1 RGB off a maze pixel batch."""
    return batch["image"].to(device, torch.float32)


def _draw_clip_len(buckets: list[int], seed: int, step: int) -> int:
    """Pick this step's clip length from ``buckets``, identically on every rank.

    Seeded by ``(seed, step)`` rather than drawn from the ambient RNG: under DDP a rank that
    picked a different ``T`` would build a different graph and desync the gradient all-reduce.
    Every bucket must be ``4k + 1`` so Wan-VAE's 4x temporal fold consumes the clip exactly
    (a plain ``T=36`` silently drops its last 3 frames).
    """
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    return int(buckets[int(torch.randint(len(buckets), (1,), generator=g))])


def _validate_buckets(buckets: list[int], num_views: int) -> None:
    """Reject bucket lists the VAE or the loader cannot serve."""
    bad = [t for t in buckets if t < 1 or (t - 1) % 4 != 0]
    if bad:
        raise ValueError(f"train.frame_buckets entries must be 4k+1 (1, 5, 9, 17, 33, ...); got {bad}")
    too_long = [t for t in buckets if t > num_views]
    if too_long:
        raise ValueError(
            f"train.frame_buckets {too_long} exceed data.num_views={num_views}; "
            "raise data.num_views to the largest bucket"
        )


@restores_train_mode
@torch.no_grad()
def evaluate(
    vae,
    ds,
    cfg,
    device,
    lpips_fn=None,
    enable_viz: bool = True,
    prefix: str = "eval",
    n_scenes: int | None = None,
) -> tuple[dict, dict]:
    """Score deterministic reconstruction on held-out scenes.

    Uses ``mu`` rather than a sample so the numbers are reproducible across evals. Metrics
    come from :mod:`src.metrics` and are computed on ``[0, 1]`` frames folded into the batch
    dimension.

    Args:
        vae: The bare ``WanVAE_`` (not the DDP wrapper or :class:`VaeReconstructor`).
        ds: Eval dataset (per-scene indexed).
        cfg: Hydra config (reads ``cfg.evaluate.num_frames``).
        device: Target device.
        lpips_fn: The training LPIPS module, reused so eval does not load a second copy.
            Falls back to :func:`src.metrics.compute_lpips` when ``None``.
        enable_viz: Log the ground-truth / reconstruction / difference video of the first scene.
        prefix: Wandb metric prefix.
        n_scenes: Cap on scenes scored; ``None`` scores all.

    Returns:
        ``(log, decoded)``: the wandb-ready dict and the raw uint8 videos.
    """
    vae.eval()
    m = vae
    scale = latent_scale(device)
    n = len(ds) if n_scenes is None else min(len(ds), n_scenes)
    t_eval = int(cfg.evaluate.get("num_frames", 33))

    sums = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "l1": 0.0, "kl": 0.0}
    cnt = 0
    decoded = {}
    log = {}

    for si in range(n):
        sample = ds[si]
        frames = sample["image"].unsqueeze(0).to(device, torch.float32)[:, :t_eval]  # (1, T, 3, H, W)
        recon, mu_raw, log_var = vae_reconstruct(m, frames, scale, deterministic=True)

        target = frames.mul(2.0).sub(1.0)
        rec01 = recon.add(1.0).div(2.0).clamp(0.0, 1.0)
        flat_p = rearrange(rec01, "b t c h w -> (b t) c h w")
        flat_g = rearrange(frames, "b t c h w -> (b t) c h w")

        sums["l1"] += float((recon - target).abs().mean())
        sums["kl"] += float(kl_loss(mu_raw, log_var))
        sums["psnr"] += float(compute_psnr(flat_p, flat_g))
        sums["ssim"] += float(compute_ssim(flat_p, flat_g))
        sums["lpips"] += float(
            lpips_fn(flat_p.mul(2.0).sub(1.0), flat_g.mul(2.0).sub(1.0)).mean()
            if lpips_fn is not None
            else compute_lpips(flat_p, flat_g)
        )
        cnt += 1

        if si == 0 and enable_viz:
            # The helper always prepends the ground-truth frame 0 to the prediction stream, so
            # position 0 of the recon / diff panels is not a reconstruction: frame-0 quality shows
            # in the scalar metrics above (which cover every frame), not in these videos.
            vid = gt_pred_diff_videos(frames, rec01[:, 1:], None, 1, size=256, pixel_space=True)
            decoded["gt"] = vid["gt"]
            decoded["recon"] = vid["pred"]
            decoded["diff5x"] = vid["diff5x"]

    vae.train()

    for k, v in sums.items():
        log[f"{prefix}/{k}"] = v / max(1, cnt)

    log |= video_log(prefix, decoded)

    return log, decoded


def _param_breakdown(model: torch.nn.Module) -> dict[str, int]:
    """Count parameters per top-level component, plus the trainable total."""
    counts: dict[str, int] = {}
    for name, p in model.named_parameters():
        top = name.split(".", 1)[0]
        counts[top] = counts.get(top, 0) + p.numel()
    ordered = dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": sum(counts.values()), "trainable": trainable, **ordered}


_RUN_KEYS = ("loss", "l1", "lpips", "kl", "psnr", "clip_len", "n")


def train_step(model, frames: Tensor, scale, lpips_fn, lam: dict, amp_dtype) -> tuple[Tensor, dict]:
    """Reconstruct one clip.

    Args:
        model: The DDP-visible :class:`VaeReconstructor`.
        frames: ``(B, T, 3, H, W)`` 0-1 RGB.
        scale: The latent scale of :func:`latent_scale`.
        lpips_fn: The frozen LPIPS module, or None when its weight is 0.
        lam: The loss weights ``{"l1", "lpips", "kl"}``.
        amp_dtype: The autocast dtype, or None for fp32.

    Returns:
        ``(loss, parts)``: the weighted loss, and its L1 / LPIPS / KL terms and the PSNR as floats.
    """
    target = frames.mul(2.0).sub(1.0)

    # Always call through `model`: under DDP that is the wrapper, and going around it
    # (via .module) would silently skip gradient all-reduce.
    with torch.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
        recon, mu_raw, log_var = model(frames, scale)

    loss_l1 = (recon.float() - target).abs().mean()
    loss_kl = kl_loss(mu_raw.float(), log_var.float())
    loss_lpips = loss_l1.new_zeros(())
    if lpips_fn is not None:
        p = rearrange(recon.float(), "b t c h w -> (b t) c h w").clamp(-1.0, 1.0)
        g_ = rearrange(target, "b t c h w -> (b t) c h w")
        loss_lpips = lpips_fn(p, g_).mean()

    loss = lam["l1"] * loss_l1 + lam["lpips"] * loss_lpips + lam["kl"] * loss_kl

    with torch.no_grad():
        mse = (recon.float().clamp(-1, 1).add(1).div(2) - frames).pow(2).mean()

    parts = {
        "l1": float(loss_l1.detach()),
        "lpips": float(loss_lpips.detach()),
        "kl": float(loss_kl.detach()),
        "psnr": psnr_from_mse(float(mse), max_val=1.0),
    }

    return loss, parts


def _is_float(key: str, value) -> bool:  # noqa: ARG001 -- log_eval's filter signature
    """Keep every scalar in the printed eval line."""
    return isinstance(value, float)


def _baseline_eval(vae, eval_ds, cfg: DictConfig, device, lpips_fn, wandb_step: int) -> None:
    """Score and log the pretrained VAE, the reference for every later eval."""
    elog, _ = evaluate(vae, eval_ds, cfg, device, lpips_fn=lpips_fn)
    wandb.log(elog, step=wandb_step)
    print(
        "  [eval @ 0 | pretrained baseline] "
        + " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in sorted(elog.items()) if isinstance(v, float))
    )


def _scheduled_eval(vae, eval_ds, cfg: DictConfig, device, lpips_fn, step: int) -> dict:
    """Score the eval scenes, with the video every ``evaluate.viz_every_N_evals``-th eval."""
    every = int(cfg.evaluate.every_steps)
    viz_n = max(1, int(cfg.evaluate.get("viz_every_N_evals", 1)))
    elog, _ = evaluate(
        vae,
        eval_ds,
        cfg,
        device,
        lpips_fn=lpips_fn,
        enable_viz=(step // every) % viz_n == 0,
    )

    return elog


@hydra.main(version_base=None, config_path="../../configs", config_name="maze/vae")
def main(cfg: DictConfig):
    """Finetune Wan-VAE on raw 0-1 RGB clips. Hydra entry point, DDP-aware."""
    run = open_run(cfg, "vae", rank_seed=False)
    device, is_main = run.device, run.is_main

    if bool(cfg.train.get("gradient_checkpointing", False)):
        raise ValueError(
            "train.gradient_checkpointing must stay false for Wan-VAE: the temporal compression "
            "runs through the feat_cache path, whose feat_idx counter is mutated in place during "
            "forward. Recomputation walks it past the end of the cache -- the IndexError in "
            "https://github.com/Wan-Video/Wan2.1/issues/430."
        )

    buckets = [int(t) for t in cfg.train.get("frame_buckets", [33])]
    _validate_buckets(buckets, int(cfg.data.num_views))

    amp_name = cfg.train.get("amp_dtype", None)
    amp_dtype = _AMP_DTYPES[str(amp_name)] if amp_name else None

    # `vae` is the bare WanVAE_: optimizer, checkpoints and eval all target it, so saved
    # state dicts stay key-identical to Wan2.1_VAE.pth. `model` is the DDP-visible wrapper.
    vae = build_trainable_vae(cfg.model).to(device)
    model = VaeReconstructor(vae)
    scale = latent_scale(device)

    n_params = _param_breakdown(vae)  # not yet DDP-wrapped
    if is_main:
        brk = ", ".join(f"{k}={v / 1e6:.2f}" for k, v in n_params.items())
        print(f"world_size={run.world} rank={run.rank} local_rank={run.local_rank} params (M): {brk}")
        print(f"frame_buckets={buckets} amp={amp_name or 'fp32'}")

    # LPIPS is a fixed feature extractor, never trained and never in the optimizer.
    lpips_fn = None
    if float(cfg.train.get("lambda_lpips", 0.0)) > 0.0:
        import lpips as lpips_pkg

        lpips_fn = lpips_pkg.LPIPS(net=str(cfg.train.get("lpips_net", "vgg")), verbose=False)
        lpips_fn = lpips_fn.to(device).eval().requires_grad_(False)

    train_loader, train_ds, eval_ds = build_world_dataloaders(
        cfg.data, seed=cfg.seed, train_batch_size=int(cfg.train.batch_size)
    )
    if str(cfg.data.get("mode", "pixel")) != "pixel":
        raise ValueError(f"train_vae needs raw pixels; got data.mode={cfg.data.get('mode')!r}")

    if is_main:
        print(f"streaming raw-pixel train; eval scenes={len(eval_ds)} T={train_ds.num_frames}")

    optim = build_optimizer(vae, cfg, is_main=is_main)
    max_steps = int(cfg.train.max_steps)
    _ss = cfg.train.get("stop_steps", None)
    stop_steps = min(int(_ss), max_steps) if _ss is not None else max_steps

    start_step, resume_run_id, schedule_offset = maybe_resume(cfg, vae, optim)
    lr_plan = LrPlan.read(cfg, optim, start_step, schedule_offset)
    wandb_step_offset = schedule_offset
    if is_main and lr_plan.resume_start_ratio > 0:
        print(
            f"[vae] resume LR ramp: {lr_plan.resume_start_ratio * lr_plan.base_lr:.2e} -> "
            f"{lr_plan.ramp_target() * lr_plan.base_lr:.2e} "
            f"over {lr_plan.resume_ramp_steps} steps (schedule_offset={schedule_offset})"
        )

    # T=1 clips run a single encode chunk / single decode step, and Resample skips its
    # temporal time_conv on the first chunk: those params then get no gradient that step.
    model = wrap_ddp(run, model, find_unused_parameters=1 in buckets)
    run_id = build_wandb(cfg, vae, run.out_dir, resume_run_id, is_main, n_params=n_params)
    stop = sigterm_flag()

    lam = {
        "l1": float(cfg.train.get("lambda_l1", 3.0)),
        "lpips": float(cfg.train.get("lambda_lpips", 3.0)),
        "kl": float(cfg.train.get("lambda_kl", 3.0e-6)),
    }
    save_steps = int(cfg.logger.save_steps)
    model.train()

    # Baseline eval before the first optimizer step: the pretrained VAE, the reference for every
    # later eval.
    if is_main and bool(cfg.evaluate.get("at_start", True)) and start_step == 1:
        guarded_eval(_baseline_eval, vae, eval_ds, cfg, device, lpips_fn, wandb_step_offset)

    maybe_barrier()

    batches = Batches(train_loader)
    t_log = time.time()
    running = dict.fromkeys(_RUN_KEYS, 0.0)
    saved = {"run_id": run_id, "schedule_offset": schedule_offset, "ema": None, "require_finite": False}

    for step in range(start_step, stop_steps + 1):
        if stop[0]:
            if is_main:
                print(f"SIGTERM at step {step} -- saving latest (state @ step {step - 1})")
                save_latest(run, vae, optim, step - 1, **saved)

            maybe_barrier()
            break

        batch = batches.next()
        lr = lr_plan.set(optim, step)

        t_clip = _draw_clip_len(buckets, int(cfg.seed), step)
        frames = _batch_to_frames(batch, device)[:, :t_clip]  # (B, t_clip, 3, H, W)
        loss, parts = train_step(model, frames, scale, lpips_fn, lam, amp_dtype)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for p in vae.parameters() if p.requires_grad], float(cfg.train.grad_clip)
        )
        optim.step()

        running["loss"] += float(loss.detach())
        for key, value in parts.items():
            running[key] += value

        running["clip_len"] += t_clip
        running["n"] += 1

        if step % int(cfg.logger.log_interval) == 0:
            dt = time.time() - t_log
            # An average of rank means, plus the last step's gradient norm.
            nn_ = max(1, running["n"])
            means = {k: running[k] / nn_ for k in ("loss", "l1", "lpips", "kl", "psnr", "clip_len")}
            s = reduce_avg(means | {"gnorm": float(gnorm)}, device)
            log = {
                "train/loss": s["loss"],
                "train/loss_l1": s["l1"],
                "train/loss_lpips": s["lpips"],
                "train/loss_kl": s["kl"],
                "train/psnr": s["psnr"],
                "train/clip_len": s["clip_len"],
                "train/grad_norm": s["gnorm"],
                "train/lr": lr,
                "train/steps_per_sec": int(cfg.logger.log_interval) / max(dt, 1e-6),
                "train/step": step + wandb_step_offset,
            }

            if is_main:
                wandb.log(log, step=step + wandb_step_offset)
                print(
                    f"step {step:6d} | loss {s['loss']:.4f} | l1 {s['l1']:.4f} | lpips {s['lpips']:.4f} "
                    f"| kl {s['kl']:.1f} | psnr {s['psnr']:.2f} | T {s['clip_len']:.1f} "
                    f"| gnorm {s['gnorm']:.2f} | lr {lr:.2e} | {log['train/steps_per_sec']:.2f} it/s"
                )

            running = dict.fromkeys(_RUN_KEYS, 0.0)
            t_log = time.time()

        if step % int(cfg.evaluate.every_steps) == 0:
            if is_main:
                elog = guarded_eval(_scheduled_eval, vae, eval_ds, cfg, device, lpips_fn, step)
                if elog is not None:
                    log_eval(elog, step, step + wandb_step_offset, shown=_is_float, digits=4)

            maybe_barrier()

        if save_steps and step % save_steps == 0:
            if is_main:
                save_step(run, vae, optim, step, **saved, gate_on_latest=False)

            maybe_barrier()

    if is_main and not stop[0]:
        save_latest(run, vae, optim, stop_steps, **saved)

    close_run(run, stopped=stop[0])


if __name__ == "__main__":
    main()
