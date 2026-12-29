"""Train ``DiTCausal``, the chunk-causal, teacher-forced DiT baseline without a memory.

One forward builds ``[ sink | context | generation ]`` and produces a flow-matching v-prediction on
the generation frames ``[1, T)``. A generation chunk attends to the clean sink, the clean
ground-truth history below its start (teacher forcing), and its own chunk. Each generation chunk of
``N`` frames gets its own noise level (see ``build_noisy_gen``); the loss is the v-MSE on generation
tokens only.

The context stream is clean by construction, so the train / rollout mismatch is exposure bias: at
rollout the context holds the model's own generations. ``model.ctx_noise`` addresses it (noise a
subset of context frames, stamp their true level), and ``eval/psnr_tf - eval/psnr_ar`` measures it.

Warm-starts from the bidirectional-pretraining EMA checkpoint through ``checkpoint_paths.init_from``
(strict load: the state dicts are key-identical, the camera PRoPE being a parameter-free rotation),
skipped whenever ``checkpoint_paths.resume`` is set.

Usage:
    python -m src.training.train_dit_causal --config-name baselines/causal_full
"""

from __future__ import annotations

import time
from functools import partial

import hydra
import numpy as np
import torch
import wandb
from omegaconf import DictConfig

import src.configuration.resolvers as resolvers  # noqa: F401 -- registers OmegaConf resolvers
from src.data import build_world_dataloaders
from src.diffusion.timesteps import sample_chunk_t
from src.inference.rollout.causal import causal_generate_ar
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit_causal
from src.training.eval_pieces import X0_VIZ_T, X0Scores, eval_decoder, map_panel, rf_x0, video_log
from src.training.inputs import dit_inputs, scene_batch
from src.training.noising import add_v_stats, build_noisy_gen, num_chunks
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
    reduce_means,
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
    """Score single-pass chunk denoising, plus the teacher-forced and autoregressive rollouts.

    Over all scenes: ``mse_x0`` / ``psnr_x0`` at seeded per-chunk noise levels and
    ``psnr_x0_t{25,50,75}`` with all chunks at a fixed level (:class:`X0Scores`). On the first scene
    (when ``enable_viz``), decoded panels: ``gt``, ``pred_tf`` (teacher-forced rollout, ``psnr_tf``),
    ``pred_ar`` (autoregressive rollout, ``psnr_ar``), ``x0_t50`` (single-pass reconstruction at
    ``X0_VIZ_T``) and ``map`` (the top-down maze layout).

    Args:
        model: The (unwrapped) :class:`~src.model.dit.dit_causal.DiTCausal`.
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
    try:
        return _evaluate_inner(model, ds, cfg, device, dtype, enable_viz, prefix, n_scenes)
    finally:
        # The caller swallows eval exceptions; without this a mid-eval failure would leave the
        # model in eval() mode and silently disable ctx_noise and gradient checkpointing.
        model.train()


@torch.no_grad()
def _evaluate_inner(model, ds, cfg, device, dtype, enable_viz, prefix, n_scenes) -> tuple[dict, dict]:
    """Body of :func:`evaluate`; see its docstring."""
    N = unwrap(model).chunk_n
    n = len(ds) if n_scenes is None else min(len(ds), n_scenes)
    scores = X0Scores()
    decoded: dict = {}
    log: dict = {}

    for si in range(n):
        sample = ds[si]
        latents, c2w_norm, K = dit_inputs(scene_batch(sample), device, dtype)
        B, T = latents.shape[:2]
        gt_q = latents[:, 1:].float()

        # Seeded per-scene levels and noise, so eval PSNR is comparable across steps. Per-chunk levels
        # through the mixture the training step uses.
        gen = torch.Generator(device=device).manual_seed(1_000_000 + si)
        t_gen = sample_chunk_t(B, num_chunks(T, N), device, cfg.train.t_sampling, generator=gen)
        _, x0_viz = scores.score(partial(rf_x0, model, latents, c2w_norm, K, N, gen, dtype), t_gen, gt_q)

        if si == 0 and enable_viz:
            vae_dec = eval_decoder(cfg)
            n_steps = int(cfg.evaluate.get("num_denoise_steps", 35))
            wan_shift = float(cfg.train.t_sampling.get("wan_shift", 1.0))
            ctx_res = float(cfg.evaluate.get("ctx_residual_t", 0.0))
            roll = {
                "num_denoise_steps": n_steps,
                "wan_shift": wan_shift,
                "seed": 1_000_000,
                "use_kv_cache": bool(cfg.evaluate.get("use_kv_cache", False)),
            }

            pred_tf = causal_generate_ar(model, latents, c2w_norm, K, teacher_force=True, **roll)
            pred_ar = causal_generate_ar(
                model, latents, c2w_norm, K, teacher_force=False, ctx_residual_t=ctx_res, **roll
            )
            log[f"{prefix}/psnr_tf"] = psnr_from_mse(float((pred_tf.float() - gt_q).pow(2).mean()))
            log[f"{prefix}/psnr_ar"] = psnr_from_mse(float((pred_ar.float() - gt_q).pow(2).mean()))

            vid = gt_pred_diff_videos(latents, pred_tf.to(dtype), vae_dec, 1, size=256, chunk_n=N)
            decoded["gt"] = vid["gt"]
            decoded["pred_tf"] = vid["pred"]
            decoded["pred_ar"] = gt_pred_diff_videos(
                latents, pred_ar.to(dtype), vae_dec, 1, size=256, chunk_n=N, gt=False, diff=False
            )["pred"]

            # Single-pass reconstruction at a fixed level; pairs with the eval/psnr_x0_t* scalars.
            decoded[f"x0_t{int(X0_VIZ_T * 100):02d}"] = gt_pred_diff_videos(
                latents, x0_viz.to(dtype), vae_dec, 1, size=256, chunk_n=N, gt=False, diff=False
            )["pred"]

            maze = map_panel(sample, T, vid["gt"].shape[0])
            if maze is not None:
                decoded["map"] = maze

    log |= scores.log(prefix)
    log |= video_log(prefix, decoded)

    return log, decoded


def _revisit_weights(
    batch: dict, T: int, weight: float, device, gap: int = 10, ptol: float = 0.6, deg: float = 35.0
) -> torch.Tensor:
    """Return per-frame loss weights: ``weight`` on frames with an earlier same-pose match, 1 elsewhere.

    Normalized to mean 1 so the loss scale is unchanged. Poses arrive at the pixel rate and are
    folded to the T latent frames with the same ``::step`` causal owners as the encoder. A match is
    a frame at least ``gap`` latent frames earlier, within ``ptol`` maze cells and ``deg`` degrees of
    heading.
    """
    pos_b = batch["agent_pos"].cpu().numpy()
    dir_b = batch["agent_dir"].cpu().numpy()
    B = pos_b.shape[0]
    step = max(1, (pos_b.shape[1] - 1) // (T - 1))
    ctol = float(np.cos(np.deg2rad(deg)))
    w = np.ones((B, T - 1), dtype=np.float32)
    for b in range(B):
        pos = pos_b[b, ::step][:T]
        d = dir_b[b, ::step][:T]
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        for f in range(1, T):
            hi = f - gap
            if hi <= 0:
                continue
            near = np.linalg.norm(pos[:hi] - pos[f], axis=1) < ptol
            if near.any() and (d[:hi][near] @ d[f] > ctol).any():
                w[b, f - 1] = weight
    w = w / max(float(w.mean()), 1e-9)
    return torch.from_numpy(w).to(device)


def _maybe_warm_start(cfg: DictConfig, model, is_main: bool) -> None:
    """Strict-load ``checkpoint_paths.init_from`` into the freshly built model.

    No-op when ``init_from`` is unset. Skipped when ``checkpoint_paths.resume`` is set (the resume
    checkpoint already carries trained weights, and ``maybe_resume`` loads it later). Call on the
    CPU-resident model, before the EMA deepcopy and the DDP wrap, so both start from the warm weights.
    """
    cp = cfg.get("checkpoint_paths", None)
    init = cp.get("init_from", None) if cp is not None else None
    if not init:
        return

    if cp.get("resume", None):
        if is_main:
            print("[dit_causal] skipping init_from: checkpoint_paths.resume is set")

        return

    sd = torch.load(init, map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
    model.load_state_dict(sd, strict=True)
    if is_main:
        print(f"[dit_causal] warm-start (strict) from {init}")


# Interval sums: plain sums for the per-step scalars, raw sums with their element counts for the
# noise-level bins, so the log block can sum-all_reduce one vector and divide by the counts.
_RUN_KEYS = ("loss", "gnorm", "mse_x0", "v_ratio", "v_lo", "n_lo", "v_mid", "n_mid", "v_hi", "n_hi", "n")


def train_step(model, batch: dict, cfg: DictConfig, N: int, device, dtype) -> tuple[torch.Tensor, dict]:
    """Run one teacher-forced chunk-causal v-prediction forward.

    Returns:
        ``(loss, tensors)``: the (optionally revisit-weighted) v-MSE over the generation frames, and
        the tensors the step statistics read.
    """
    latents, c2w_norm, K = dit_inputs(batch, device, dtype, cam_fp32=bool(cfg.train.get("cam_fp32", False)))
    B, T = latents.shape[:2]

    t_gen = sample_chunk_t(B, num_chunks(T, N), device, cfg.train.t_sampling)  # (B, C)
    noisy_gen, v_target, t_frame = build_noisy_gen(latents, t_gen, N)

    # Optional revisit-weighted loss (train.revisit_weight, default off): upweight the
    # per-frame v-MSE on frames with an earlier same-pose match, the only frames where
    # retrieval can be rewarded. Mean-1 normalized, so off equals the unweighted mean.
    rw_val = float(cfg.train.get("revisit_weight", 0) or 0)
    rw = _revisit_weights(batch, T, rw_val, device) if rw_val > 1 else None

    with torch.autocast("cuda", dtype=dtype):
        v_pred = model(latents, c2w_norm, K, noisy_gen.to(dtype), t_gen)
        v_pf_loss = (v_pred.float() - v_target.float()).pow(2).mean(dim=(2, 3, 4))  # (B, T-1)
        loss = (v_pf_loss * rw).mean() if rw is not None else v_pf_loss.mean()

    tensors = {
        "latents": latents,
        "noisy_gen": noisy_gen,
        "v_target": v_target,
        "v_pred": v_pred,
        "t_frame": t_frame,
    }

    return loss, tensors


@hydra.main(version_base=None, config_path="../../configs", config_name="baselines/causal_full")
def main(cfg: DictConfig):
    """Train ``DiTCausal`` on Wan-VAE-encoded Memory Maze (teacher-forced chunk-causal v-prediction).

    Hydra entry point. DDP-aware (no-op outside torchrun), resume-friendly (SIGTERM saves ``latest.pt``).
    """
    run = open_run(cfg, "dit_causal", rank_seed=True)
    device, dtype, is_main = run.device, run.dtype, run.is_main

    model = build_dit_causal(cfg)
    _maybe_warm_start(cfg, model, is_main)
    model = place_model(run, model)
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
    N = unwrap(model).chunk_n
    start_step, resume_run_id, schedule_offset = maybe_resume(cfg, model, optim)
    lr_plan = LrPlan.read(cfg, optim, start_step, schedule_offset)
    wandb_step_offset = schedule_offset  # the wandb axis follows the schedule axis

    ema = build_ema(run, model)  # starts from the warm-started weights
    if is_main:
        lr_plan.announce(run.tag)

    model = wrap_ddp(run, model, find_unused_parameters=False)
    run_id = build_wandb(cfg, unwrap(model), run.out_dir, resume_run_id, is_main, n_params=n_params)
    stop = sigterm_flag()

    save_steps = int(cfg.logger.save_steps)
    model.train()
    batches = Batches(train_loader)
    t_log = time.time()
    running = dict.fromkeys(_RUN_KEYS, 0.0)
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
        loss, tensors = train_step(model, batch, cfg, N, device, dtype)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
        optim.step()
        if ema is not None:
            ema.update()

        running["loss"] += float(loss.detach())
        running["gnorm"] += float(gnorm)
        running["n"] += 1
        add_v_stats(running, tensors)

        if step % int(cfg.logger.log_interval) == 0:
            dt = time.time() - t_log
            keys = ("loss", "gnorm", "mse_x0", "v_ratio", "v_lo", "v_mid", "v_hi")
            cnts = ("n", "n", "n", "n", "n_lo", "n_mid", "n_hi")
            vals = reduce_means(running, keys, cnts, device)
            log = {
                "train/loss": vals["loss"],
                "train/grad_norm": vals["gnorm"],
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
                    f"| gnorm {log['train/grad_norm']:.2f} | lr {lr:.2e} "
                    f"| {log['train/steps_per_sec']:.2f} it/s"
                )

            running = dict.fromkeys(_RUN_KEYS, 0.0)
            t_log = time.time()

        # Save before the eval, so an eval failure cannot cost the checkpoint.
        if save_steps and step % save_steps == 0:
            if is_main:
                save_step(run, model, optim, step, **saved, gate_on_latest=False)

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
