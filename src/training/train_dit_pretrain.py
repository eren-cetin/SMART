"""Bidirectional pretraining of the maze DiT: the DiT alone, without a memory.

One forward builds ``[ sink | generation ]`` and attends all-to-all over it; frames ``[1, T)`` are
noised at one shared level and flow-matching v-predicted:

    * one ``t`` per clip (the whole clip is a single chunk),
    * ``noisy = (1 - t) * x0 + t * eps`` on the generation frames,
    * ``v_target = eps - x0``; the loss is the MSE over the generation frames.

With no draft in the sequence, the DiT has to learn the video distribution rather than copy the
memory's draft. ``src/utils/graft_dit_into_full.py`` then grafts these weights into ``MemoryDiT``,
which ``train_dit_maze`` finetunes chunk-causally with the frozen memory (``configs/maze/dit.yaml``).

Usage:
    python -m src.training.train_dit_pretrain --config-name maze/dit_pretrain
"""

from __future__ import annotations

import time
from functools import partial

import hydra
import torch
import wandb
from omegaconf import DictConfig

import src.configuration.resolvers as resolvers  # noqa: F401 -- registers OmegaConf resolvers
from src.data import build_world_dataloaders
from src.diffusion.timesteps import sample_t
from src.inference.rollout.bidir import bidir_generate
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit
from src.training.eval_pieces import X0_VIZ_T, X0Scores, eval_decoder, map_panel, rf_x0, video_log
from src.training.inputs import dit_inputs, scene_batch
from src.training.nan_guard import NanGuard, skip_nonfinite
from src.training.noising import add_v_stats, build_noisy_gen
from src.training.runtime.model_checkpoint import maybe_resume
from src.training.runtime.optimizer_prep import build_optimizer, param_breakdown
from src.training.runtime.run import (
    Batches,
    LrPlan,
    build_ema,
    close_run,
    guarded_eval,
    log_eval,
    open_run,
    place_model,
    reduce_max,
    reduce_means,
    restores_train_mode,
    resume_stream_seed,
    save_latest,
    save_step,
    scheduled_eval,
    sigterm_flag,
    tag_no_weight_decay,
    wrap_ddp,
)
from src.training.runtime.wandb import build_wandb
from src.utils.ddp import maybe_barrier, unwrap
from src.visualization.eval_videos import gt_pred_diff_videos


@restores_train_mode
@torch.no_grad()
def evaluate(
    model,
    ds,
    cfg,
    device,
    dtype,
    enable_viz: bool = True,
    prefix: str = "eval",
    n_scenes: int | None = None,
) -> tuple[dict, dict]:
    """Score single-pass denoising, plus a multi-step whole-clip rollout on the first scene.

    Over all scenes: ``mse_x0`` / ``psnr_x0`` at a seeded noise level and ``psnr_x0_t{25,50,75}`` at fixed
    ones (:class:`X0Scores`). On the first scene (when ``enable_viz``), four decoded panels: ``gt``;
    ``pred``, a ``num_denoise_steps`` Euler rollout of the whole clip from pure noise (``psnr_bidir``);
    ``x0_t50``, the single-pass reconstruction at ``X0_VIZ_T``; and ``map``, the top-down maze layout.

    Args:
        model: The (unwrapped) :class:`DiTBidir`.
        ds: Eval dataset (per-scene indexed).
        cfg: Hydra config (reads ``cfg.evaluate.*`` and ``cfg.train.t_sampling``).
        device: Target device.
        dtype: Compute dtype.
        enable_viz: Decode and log the videos of the first scene (scalars always run).
        prefix: Wandb metric prefix (``eval`` or ``eval_train``).
        n_scenes: Cap on scenes scored; ``None`` scores all.

    Returns:
        ``(log, decoded)``: the wandb-ready scalar and video dict, and the raw uint8 videos.
    """
    model.eval()
    n = len(ds) if n_scenes is None else min(len(ds), n_scenes)
    scores = X0Scores()
    decoded: dict = {}
    log: dict = {}

    for si in range(n):
        sample = ds[si]
        latents, c2w_norm, K = dit_inputs(scene_batch(sample), device, dtype)
        B, T = latents.shape[:2]
        N = T - 1  # whole clip = one chunk -> one shared noise level
        gt_q = latents[:, 1:].float()

        # Seeded per-scene level and noise, so eval PSNR is comparable across steps.
        gen = torch.Generator(device=device).manual_seed(1_000_000 + si)
        t_gen = sample_t(B, 1, device, cfg.train.t_sampling, generator=gen)
        _, x0_viz = scores.score(partial(rf_x0, model, latents, c2w_norm, K, N, gen, dtype), t_gen, gt_q)

        if si == 0 and enable_viz:
            vae_dec = eval_decoder(cfg)
            n_steps = int(cfg.evaluate.get("num_denoise_steps", 35))
            wan_shift = float(cfg.train.t_sampling.get("wan_shift", 1.0))
            pred = bidir_generate(
                model, latents, c2w_norm, K, num_denoise_steps=n_steps, wan_shift=wan_shift, seed=1_000_000
            )
            log[f"{prefix}/psnr_bidir"] = psnr_from_mse(float((pred.float() - gt_q).pow(2).mean()))

            vid = gt_pred_diff_videos(latents, pred.to(dtype), vae_dec, 1, size=256, chunk_n=N)
            decoded["gt"] = vid["gt"]
            decoded["pred"] = vid["pred"]

            # Single-pass reconstruction at a fixed level; pairs with the eval/psnr_x0_t* scalars.
            decoded[f"x0_t{int(X0_VIZ_T * 100):02d}"] = gt_pred_diff_videos(
                latents, x0_viz.to(dtype), vae_dec, 1, size=256, chunk_n=N, gt=False, diff=False
            )["pred"]

            maze = map_panel(sample, T, vid["gt"].shape[0])
            if maze is not None:
                decoded["map"] = maze

    model.train()
    log |= scores.log(prefix)
    log |= video_log(prefix, decoded)

    return log, decoded


# Interval sums: plain sums for the per-step scalars, raw sums with their element counts for the
# noise-level bins, so the log block can sum-all_reduce one vector and divide by the counts.
_RUN_KEYS = (
    "loss", "gnorm", "gnorm_max", "mse_x0", "v_ratio",
    "v_lo", "n_lo", "v_mid", "n_mid", "v_hi", "n_hi", "n",
)  # fmt: skip


def train_step(model, batch: dict, t_sampling_cfg, device, dtype) -> tuple[torch.Tensor, dict]:
    """Run one bidirectional v-prediction forward.

    Returns:
        ``(loss, tensors)``: the v-MSE over the generation frames, and the tensors the step statistics
        and the non-finite dump read.
    """
    latents, c2w_norm, K = dit_inputs(batch, device, dtype)
    B, T = latents.shape[:2]

    # One diffusion timestep for the whole clip (bidirectional attention means every visible
    # token must share the query's level). N = T - 1 puts every generation frame in chunk 0,
    # so build_noisy_gen's per-chunk expansion broadcasts the single level over all frames.
    N = T - 1
    t_gen = sample_t(B, 1, device, t_sampling_cfg)  # (B, 1)
    noisy_gen, v_target, t_frame = build_noisy_gen(latents, t_gen, N)

    with torch.autocast("cuda", dtype=dtype):
        v_pred = model(latents, c2w_norm, K, noisy_gen.to(dtype), t_gen)
        loss = (v_pred.float() - v_target.float()).pow(2).mean()  # (B, T-1, C, H, W) v-MSE

    tensors = {
        "latents": latents,
        "noisy_gen": noisy_gen,
        "t_gen": t_gen,
        "v_target": v_target,
        "v_pred": v_pred,
        "t_frame": t_frame,
    }

    return loss, tensors


@hydra.main(version_base=None, config_path="../../configs", config_name="maze/dit_pretrain")
def main(cfg: DictConfig):
    """Train ``DiTBidir`` on Wan-VAE-encoded Memory Maze (bidirectional v-prediction).

    Hydra entry point. DDP-aware (no-op outside torchrun), resume-friendly (SIGTERM saves ``latest.pt``).
    """
    run = open_run(cfg, "dit_pretrain", rank_seed=True)
    device, dtype, is_main = run.device, run.dtype, run.is_main

    # A config without model.arch builds the camera-free `bidir` model; configs/maze/dit_pretrain.yaml
    # sets arch=bidir_prope, the camera-conditioned variant.
    model = place_model(run, build_dit(cfg, arch=str(cfg.model.get("arch", "bidir"))))
    model.gradient_checkpointing = bool(cfg.train.gradient_checkpointing)

    n_params = param_breakdown(model)  # model not yet DDP-wrapped
    if is_main:
        brk = ", ".join(f"{k}={v / 1e6:.2f}" for k, v in n_params.items())
        print(f"world_size={run.world} rank={run.rank} local_rank={run.local_rank} params (M): {brk}")

    # The loader already splits its shards across nodes and workers; no DistributedSampler under DDP.
    train_loader, train_ds, eval_ds = build_world_dataloaders(
        cfg.data, resume_stream_seed(run), int(cfg.train.batch_size)
    )
    eval_ds = train_ds if cfg.data.max_shards is not None else eval_ds
    if is_main:
        print(
            f"streaming train (eval-slice={len(train_ds)}) eval scenes={len(eval_ds)} T={train_ds.num_frames}"
        )

    tag_no_weight_decay(run, model)
    optim = build_optimizer(unwrap(model), cfg, is_main=is_main)
    max_steps = int(cfg.train.max_steps)
    start_step, resume_run_id, schedule_offset = maybe_resume(cfg, model, optim)
    lr_plan = LrPlan.read(cfg, optim, start_step, schedule_offset)
    wandb_step_offset = schedule_offset  # the wandb axis follows the schedule axis

    # checkpoints/latest.ema.pt is the file the memory-conditioned DiT is grafted from: a plain
    # model-format state dict.
    ema = build_ema(run, model)
    if is_main:
        lr_plan.announce(run.tag)

    # A plain static DiT (no memory, no pooler): every parameter gets a gradient on every step.
    model = wrap_ddp(run, model, find_unused_parameters=False)
    run_id = build_wandb(cfg, unwrap(model), run.out_dir, resume_run_id, is_main, n_params=n_params)
    stop = sigterm_flag()

    save_steps = int(cfg.logger.save_steps)
    t_sampling_cfg = cfg.train.t_sampling
    model.train()
    batches = Batches(train_loader)
    t_log = time.time()
    running = dict.fromkeys(_RUN_KEYS, 0.0)
    # A single non-finite gradient reaches every parameter in one step (clip_grad_norm_'s NaN
    # coefficient), so the step is skipped before the optimizer and the EMA can persist it.
    guard = NanGuard(max_consecutive=int(cfg.train.get("nan_max_consecutive", 10)))
    saved = {"run_id": run_id, "schedule_offset": schedule_offset, "ema": ema, "require_finite": True}

    for step in range(start_step, max_steps + 1):
        if stop[0]:
            if is_main:
                print(f"SIGTERM at step {step} -- saving latest (state @ step {step - 1})")
                save_latest(run, model, optim, step - 1, **saved)

            maybe_barrier()
            break

        batch = batches.next()
        lr = lr_plan.set(optim, step)
        loss, tensors = train_step(model, batch, t_sampling_cfg, device, dtype)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))

        dump = {k: tensors[k] for k in ("latents", "noisy_gen", "t_gen", "v_target")}
        if skip_nonfinite(guard, step, loss, gnorm, unwrap(model), optim, dump, batch, device):
            continue  # no optim.step(), no ema.update(), and no metric accumulation

        optim.step()
        if ema is not None:
            ema.update()

        running["loss"] += float(loss.detach())
        running["gnorm"] += float(gnorm)
        running["gnorm_max"] = max(running["gnorm_max"], float(gnorm))
        running["n"] += 1
        add_v_stats(running, tensors)

        if step % int(cfg.logger.log_interval) == 0:
            dt = time.time() - t_log
            keys = ("loss", "gnorm", "mse_x0", "v_ratio", "v_lo", "v_mid", "v_hi")
            cnts = ("n", "n", "n", "n", "n_lo", "n_mid", "n_hi")
            vals = reduce_means(running, keys, cnts, device)
            # gnorm_max is a maximum, not a sum: a single spiking step is invisible once averaged.
            gmax = reduce_max(running["gnorm_max"], device)
            log = {
                "train/loss": vals["loss"],
                "train/grad_norm": vals["gnorm"],
                "train/grad_norm_max": gmax,
                "train/steps_skipped": float(guard.n_skipped),
                "train/psnr_x0": psnr_from_mse(max(vals["mse_x0"], 1e-12)),
                "train/loss_t_lo": vals["v_lo"],
                "train/loss_t_mid": vals["v_mid"],
                "train/loss_t_hi": vals["v_hi"],
                "train/v_std_ratio": vals["v_ratio"],
                "train/lr": lr,
                "train/steps_per_sec": int(cfg.logger.log_interval) / max(dt, 1e-6),
                "train/step": step + wandb_step_offset,
            }

            if is_main:
                wandb.log(log, step=step + wandb_step_offset)
                print(
                    f"step {step:6d} | loss {log['train/loss']:.4f} "
                    f"| psnr_x0 {log['train/psnr_x0']:.2f} "
                    f"| gnorm {log['train/grad_norm']:.2f}/{log['train/grad_norm_max']:.2f} "
                    f"| lr {lr:.2e} | {log['train/steps_per_sec']:.2f} it/s"
                    + (f" | SKIPPED {guard.n_skipped}" if guard.n_skipped else "")
                )

            running = dict.fromkeys(_RUN_KEYS, 0.0)
            t_log = time.time()

        # Save before the eval, so an eval failure cannot cost the checkpoint.
        if save_steps and step % save_steps == 0:
            if is_main:
                save_step(run, model, optim, step, **saved, gate_on_latest=True)

            maybe_barrier()

        if step % int(cfg.evaluate.every_steps) == 0:
            if is_main:
                eval_args = (evaluate, unwrap(model), eval_ds, train_ds, cfg, device, dtype, step)
                elog = guarded_eval(scheduled_eval, *eval_args)
                if elog is not None:
                    log_eval(elog, step, step + wandb_step_offset)

            maybe_barrier()

    if is_main and not stop[0]:
        save_latest(run, model, optim, max_steps, **saved)

    close_run(run, stopped=stop[0])


if __name__ == "__main__":
    main()
