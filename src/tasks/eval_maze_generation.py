"""Memory-retrieval (reverse-recall) eval of a memory-conditioned DiT.

The memory+DiT counterpart of :mod:`src.tasks.eval_memory`, on the same trajectory-reversal episodes.
The forward leg prefills the memory and the turn+backward span is generated chunk by chunk
(:func:`~src.inference.rollout.reverse.generate_reverse`); generated chunks are written back into the
memory, so later drafts mix forward recall with generated content.

Two curves are scored against GT in every metric family, ``gen`` (the DiT's generation) and ``coarse``
(the draft it sharpened); their gap is what the DiT adds on top of the memory read. ``score_return_only``
drops the in-place turn leg from what is scored (the videos still show turn+return).

Outputs land in ``${run_dir}/eval/step_{step:06d}[_ema]/retrieval${out_suffix}``: per-scene mp4s
(``forward_gt`` / ``reverse_gt`` / ``reverse_coarse`` / ``reverse_gen`` / ``reverse_conf`` and the
top-down maps), a per-scene and an aggregate ``metrics.json`` in the ``metrics`` Hydra group's schema
(``configs/metrics/*.yaml``, default ``full_eval``), and the ``per_frame_psnr.png`` /
``per_frame_image_metrics.png`` curves.

Usage:
  python -m src.tasks.eval_maze_generation run_dir=outputs/eval/maze/dit checkpoint=checkpoints/maze/dit.pt \
      memory_ckpt=checkpoints/maze/memory.pt vae_path=checkpoints/maze/vae.pt \
      data_root=data/maze/eval/401x64x64 num_eval_scenes=4
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import src.configuration.resolvers  # noqa: F401 -- registers the topk_from_ratio (+ other) OmegaConf resolvers
from src.inference.eval_setup import (
    camera_pitch,
    checkpoint_file,
    checkpoint_step,
    load_run_cfg,
    memory_data_cfg,
    read_weights,
    viz_scenes,
)
from src.inference.rollout.reverse import generate_reverse, return_only_offsets
from src.metrics import MetricSuite
from src.metrics.psnr import psnr_from_mse
from src.model.dit import build_dit
from src.model.vae.vae_utils import vae_from_cfg
from src.tasks.reversal_common import PixelReversalDataset, mask_videos, save_mp4
from src.utils.model_cost import cost_report, format_cost, memory_rollout_cost, peak_vram_gb
from src.visualization.topdown_maze_map import topdown_video


@torch.no_grad()
def _measure_episode_cost(
    model,
    sample,
    n_steps,
    wan_shift,
    seed,
    vae_enc,
    vae_dec,
    dtype,
    device,
    ctx_stamp,
    freeze_memory,
    write_policy="always",
    novel_tau=0.35,
    generate_after_turn=False,
) -> dict:
    """Return the params and one episode's FLOPs for the whole AR rollout (drafts and denoise steps)."""

    def _run() -> dict:
        return generate_reverse(
            model, sample["full"], sample["legs"], n_steps=n_steps, wan_shift=wan_shift, seed=seed,
            vae_enc=vae_enc, vae_dec=vae_dec, dtype=dtype, device=device, ctx_stamp=ctx_stamp,
            freeze_memory=freeze_memory, write_policy=write_policy, novel_tau=novel_tau,
            generate_after_turn=generate_after_turn,
        )  # fmt: skip

    shape = {"num_denoise_steps": int(n_steps), "freeze_memory": bool(freeze_memory)}

    return memory_rollout_cost(model, _run, "fwd_gt", shape)


def _swap_memory(cfg: DictConfig, run_cfg: DictConfig) -> str | None:
    """Point the run config at ``cfg.memory_ckpt`` when given; return that path (None keeps the run's memory).

    Scores this DiT against a different memory than it trained with (the draft changes, the DiT is held
    fixed). The path drives the memory architecture, the trust-label calibration (``conf_alpha`` /
    ``conf_err_floor``) and the camera rig, so repointing it redirects all three; the weights are swapped
    at load time.
    """
    ssm_swap = cfg.get("memory_ckpt", None)
    if ssm_swap is not None:
        ssm_swap = str(ssm_swap)
        assert Path(ssm_swap).is_file(), f"memory_ckpt not found: {ssm_swap}"
        print(f"[retrieval] memory swap: {run_cfg.model.memory_ckpt}")
        print(f"[retrieval]        -> {ssm_swap}")
        run_cfg.model.memory_ckpt = ssm_swap

    return ssm_swap


def _load_model(cfg: DictConfig, run_dir: Path, run_cfg: DictConfig, ssm_swap: str | None, device, dtype):
    """Build the DiT with its frozen memory and load the checkpoint; return ``(model, ckpt_path)``."""
    model = build_dit(run_cfg).to(device, dtype)

    ckpt_path = checkpoint_file(run_dir, cfg.get("checkpoint", "latest.pt"))
    sd = read_weights(ckpt_path)
    if ssm_swap is None:
        model.load_state_dict(sd, strict=True)
    else:
        # The DiT checkpoint carries the ssm.* weights it trained against: drop them and load the
        # requested memory instead. ssm.* must be the only thing missing, so a DiT key mismatch still
        # fails.
        dit_sd = {k: v for k, v in sd.items() if not k.startswith("ssm.")}
        missing, unexpected = model.load_state_dict(dit_sd, strict=False)
        stray = [k for k in missing if not k.startswith("ssm.")]
        assert not stray, f"{ckpt_path.name} is missing non-memory keys: {stray[:5]}"
        assert not unexpected, f"{ckpt_path.name} has unexpected keys: {list(unexpected)[:5]}"
        ssm_sd = torch.load(ssm_swap, map_location="cpu")
        if isinstance(ssm_sd, dict) and "model" in ssm_sd:
            ssm_sd = ssm_sd["model"]
        model.ssm.load_state_dict({k.removeprefix("ssm."): v for k, v in ssm_sd.items()}, strict=True)
        print(
            f"[retrieval] loaded {len(dit_sd)} DiT tensors from {ckpt_path.name} + "
            f"{len(ssm_sd)} memory tensors from {Path(ssm_swap).name}"
        )
    model.eval()

    return model, ckpt_path


def _apply_model_overrides(cfg: DictConfig, model) -> None:
    """Apply the eval-time knobs that live on the model: sink index mode, constant trust."""
    # Sink temporal-index diagnostic (MemoryDiT only).
    if hasattr(model, "sink_t_mode"):
        model.sink_t_mode = str(cfg.get("sink_t_mode", "absolute"))

    # Confidence ablation: a constant in place of the estimated per-cell trust.
    if cfg.get("trust_override", None) is not None:
        assert getattr(model, "conf_cond", False), "trust_override needs a conf-conditioned DiT"
        model.trust_override = float(cfg.trust_override)
        print(f"[retrieval] trust override: every draft cell's trust = {model.trust_override:g}")


def _reversal_set(cfg: DictConfig, run_cfg: DictConfig):
    """Open the raw-pixel reversal set; return ``(ds, n, offset, eye_height, fov, pitch)``.

    The camera rig comes from the memory's own training config (a DiT run config names none), falling
    back to the dataset defaults. ``scene_offset`` shards the episode list across processes: each scores
    ``[scene_offset, scene_offset + num_eval_scenes)`` with absolute episode indices and scene
    directories, so a sharded run is interchangeable with an unsharded one.
    """
    ssm_data = memory_data_cfg(run_cfg)
    eye_height = float(run_cfg.data.get("eye_height", ssm_data.get("eye_height", 0.45)))
    fov = float(run_cfg.data.get("fov_vertical_deg", ssm_data.get("fov_vertical_deg", 80.0)))
    pitch = camera_pitch(cfg, ssm_data)  # the pose is the memory address
    cap = cfg.get("num_eval_scenes", None)
    offset = int(cfg.get("scene_offset", 0))
    ds = PixelReversalDataset(
        cfg.data_root,
        eye_height=eye_height,
        fov_vertical_deg=fov,
        height=int(ssm_data.get("height", 64)),
        width=int(ssm_data.get("width", 64)),
        pitch_deg=pitch,
        # Indexing is a header scan per shard, and only `cap` episodes are scored.
        max_episodes=None if cap is None else int(offset + cap),
    )
    n = min(int(cap), max(0, len(ds) - offset)) if cap is not None else max(0, len(ds) - offset)

    return ds, n, offset, eye_height, fov, pitch


def _scene_videos(out: dict, sample: dict, regions, generate_after_turn: bool, scene_idx: int) -> dict:
    """Collect one scene's videos: the legs, the draft, the confidence heatmap, the masks and the maps."""
    decoded = {
        "forward_gt": out["fwd_gt"],
        "reverse_gt": out["gen_gt"],
        "reverse_coarse": out["gen_coarse"],  # memory draft fed to the DiT (pre-sharpen)
        "reverse_gen": out["gen_pred"],  # DiT-sharpened generation
    }
    if out["conf_vid"] is not None:
        decoded["reverse_conf"] = out["conf_vid"]

    decoded |= mask_videos(out["gen_mask"], out["gen_pred"], out["gen_gt"], regions)

    # Top-down maps (best-effort): the trimmed GT prefix and the generated legs.
    try:
        maze = np.asarray(sample["maze_layout"])
        lp = sample["leg_pose"]
        if generate_after_turn:
            pre_pos = np.concatenate([lp["fwd"]["agent_pos"], lp["turn"]["agent_pos"]], 0)
            pre_dir = np.concatenate([lp["fwd"]["agent_dir"], lp["turn"]["agent_dir"]], 0)
            gen_pos, gen_dir = lp["bwd"]["agent_pos"], lp["bwd"]["agent_dir"]
        else:
            pre_pos, pre_dir = sample["fwd_pos"], sample["fwd_dir"]
            gen_pos, gen_dir = sample["gen_pos"], sample["gen_dir"]

        fwd_pos = np.asarray(pre_pos)[out["px_trim"] :]
        fwd_dir = np.asarray(pre_dir)[out["px_trim"] :]
        decoded["forward_map"] = topdown_video(maze, fwd_pos, fwd_dir, wall_is_zero=True)
        decoded["reverse_map"] = topdown_video(
            maze,
            np.asarray(gen_pos),
            np.asarray(gen_dir),
            prior_pos=fwd_pos,
            wall_is_zero=True,
        )
    except Exception as e:  # noqa: BLE001 -- topdown map is best-effort, never fatal
        print(f"[retrieval] scene {scene_idx:03d}: topdown map skipped: {e}")

    return decoded


def _write_plots(summary: dict, conf_acc: list[np.ndarray], out_dir: Path, n: int, n_steps: int) -> None:
    """Plot the per-frame latent-PSNR curves and the image-metric panels, gen vs coarse (best-effort)."""

    # The suite already rounded the curves into the payload.
    def _pf(curve: str, family: str, key: str) -> np.ndarray:
        pf = summary["curves"][curve].get(family, {}).get("per_frame", {}).get(key, [])
        return np.array([np.nan if v is None else v for v in pf])

    pf_gen, pf_coarse = _pf("gen", "latent", "psnr"), _pf("coarse", "latent", "psnr")
    img_gen_pf = {k: _pf("gen", "reference", k) for k in ("psnr", "ssim", "lpips")}
    img_coarse_pf = {k: _pf("coarse", "reference", k) for k in ("psnr", "ssim", "lpips")}
    img_gen_pf = {k: v for k, v in img_gen_pf.items() if v.size}
    img_coarse_pf = {k: v for k, v in img_coarse_pf.items() if v.size}

    def _pf_masked(curve: str, region: str, key: str) -> np.ndarray:
        pf = (
            summary["curves"][curve]
            .get("reference", {})
            .get("masked", {})
            .get(region, {})
            .get("per_frame", {})
            .get(key, [])
        )
        return np.array([np.nan if v is None else v for v in pf])

    regions = tuple(summary["curves"]["gen"].get("reference", {}).get("masked", {}))

    conf_pf: np.ndarray | None = None
    if conf_acc and len({c.shape[0] for c in conf_acc}) == 1:
        conf_pf = np.nanmean(np.stack(conf_acc, 0), 0)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not pf_gen.size:
            raise ValueError("latent per-frame curve disabled (metrics.latent / reference.per_frame)")

        fig, ax = plt.subplots(figsize=(7, 4))
        xs = np.arange(len(pf_gen))
        ax.plot(xs, pf_gen, marker="o", ms=3, label="gen (DiT-sharpened)")
        ax.plot(xs, pf_coarse, marker="s", ms=3, label="coarse (memory draft)")
        ax.set_xlabel("generated latent frame index (turn+bwd)")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"reverse-recall per-frame PSNR ({n} eps, {n_steps}-step)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "per_frame_psnr.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval] wrote {out_dir / 'per_frame_psnr.png'}")

    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval] per-frame plot skipped: {e}")

    # Pixel timeline, with a mean-confidence panel.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = [
            ("psnr", "PSNR (dB)"),
            ("ssim", "SSIM"),
            ("lpips", "LPIPS"),
            ("conf", "mean confidence"),
        ]
        # A coverage panel joins the grid when visibility regions were scored: a region's curve is
        # unreadable without knowing how much of the frame it covers.
        if regions:
            panels.append(("coverage", "region coverage"))

        ncol = 3 if regions else 2
        fig, axes = plt.subplots(2, ncol, figsize=(5 * ncol, 8))
        for ax, (key, ylabel) in zip(axes.flat, panels, strict=False):
            if key == "conf":
                if conf_pf is not None:
                    ax.plot(conf_pf, marker="o", ms=3, label="memory read conf")
                    ax.legend()
            elif key == "coverage":
                for region in regions:
                    ax.plot(_pf_masked("gen", region, "coverage"), lw=1.2, label=region)
                ax.set_ylim(0, 1)
                ax.legend()
            else:
                if key in img_gen_pf:
                    ax.plot(img_gen_pf[key], marker="o", ms=3, label="gen (DiT-sharpened)")
                if key in img_coarse_pf:
                    ax.plot(img_coarse_pf[key], marker="s", ms=3, label="coarse (memory draft)")
                # Masked curves as dashed overlays, against the whole-frame number they average into.
                for region in regions if key in ("psnr", "ssim") else ():
                    curve = _pf_masked("gen", region, key)
                    if curve.size:
                        ax.plot(curve, ls="--", lw=1.2, label=f"gen @{region}")

                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)

            ax.set_xlabel("pixel frame index (turn+bwd)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)

        for ax in axes.flat[len(panels) :]:
            ax.set_visible(False)

        fig.suptitle(f"reverse-recall per-frame image metrics ({n} eps, {n_steps}-step)")
        fig.tight_layout()
        fig.savefig(out_dir / "per_frame_image_metrics.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval] wrote {out_dir / 'per_frame_image_metrics.png'}")

    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval] image-metric plot skipped: {e}")


@hydra.main(version_base=None, config_path="../../configs", config_name="eval/maze_generation")
def main(cfg: DictConfig) -> None:
    """Score a memory-conditioned DiT's reverse-leg generation on a trajectory-reversal set."""
    # The seed is read below, not written into the run config.
    run_dir, run_cfg = load_run_cfg(cfg, seed=False)
    ssm_swap = _swap_memory(cfg, run_cfg)

    device = "cuda"
    dtype = torch.bfloat16
    seed = int(cfg.get("seed") or run_cfg.seed)
    torch.manual_seed(seed)

    model, ckpt_path = _load_model(cfg, run_dir, run_cfg, ssm_swap, device, dtype)

    ssm_mode = run_cfg.model.get("ssm_mode", "causal")
    assert ssm_mode == "causal", (
        f"retrieval needs a causal coarse read; ssm_mode={ssm_mode!r} would leak the GT reverse"
    )

    n_steps = int(cfg.get("num_denoise_steps", 35))
    ctx_stamp = float(cfg.get("ctx_stamp", 0.0))
    # The rollout knobs are documented on generate_reverse and in configs/eval/maze_generation.yaml.
    freeze_memory = bool(cfg.get("freeze_memory", False))
    write_policy = str(cfg.get("write_policy", "always"))
    novel_tau = float(cfg.get("novel_tau", 0.35))
    ctx_teacher_force = bool(cfg.get("ctx_teacher_force", False))
    # Score the return leg alone (return_only_offsets); false = the turn+return span.
    score_return_only = bool(cfg.get("score_return_only", False))
    generate_after_turn = bool(cfg.get("generate_after_turn", False))
    mem_translation_scale = float(cfg.get("mem_translation_scale", 1.0))
    if mem_translation_scale != 1.0:
        print(f"[retrieval] memory camera translations / {mem_translation_scale:g} (DiT cameras unscaled)")

    _apply_model_overrides(cfg, model)

    wan_shift = float(run_cfg.train.t_sampling.get("wan_shift", 1.0))

    # The checkpoint's step tags the output folder.
    step, is_ema = checkpoint_step(ckpt_path)
    step_dir = f"step_{step:06d}{'_ema' if is_ema else ''}{cfg.get('step_tag', '') or ''}"
    retr_dir = run_dir / "eval" / step_dir / f"retrieval{cfg.get('out_suffix', '')}"

    ds, n, offset, eye_height, fov, pitch = _reversal_set(cfg, run_cfg)

    fps = int(cfg.get("fps", 8))
    save_videos = cfg.get("save_videos", True)
    # Per-scene files stop after viz_n scenes; the aggregate metrics.json still covers every episode.
    viz_n = viz_scenes(cfg, n)
    # vae_from_cfg, not the bare loaders: a path alone falls back to the stock whitening, the wrong
    # space for finetuned-VAE latents.
    vae_enc, vae_dec = vae_from_cfg(run_cfg.evaluate)
    print(
        f"[retrieval] {ckpt_path} @ step {step} | chunk_n={model.chunk_n} | {n_steps}-step | "
        f"wan_shift={wan_shift} | conf_cond={model.conf_cond} | eye_height={eye_height} fov={fov} "
        f"pitch={pitch} | mem={'frozen fwd-only' if freeze_memory else 'growing'} | write_policy={write_policy}"
        f"{' | ctx=GT (teacher-forced)' if ctx_teacher_force else ''}"
        f"{f' (novel_tau={novel_tau})' if write_policy == 'novel' else ''} | "
        f"generate={'return leg only (turn given)' if generate_after_turn else 'turn+return'} | "
        f"sink_t_mode={getattr(model, 'sink_t_mode', 'n/a')} | {n}/{len(ds)} episodes -> {retr_dir}"
    )

    conf_acc: list[np.ndarray] = []  # per-frame mean confidence (conf_head models)
    write_fracs: list[float] = []  # per-episode share of generated chunks written (write_policy=novel)
    # Every turn+backward frame is generated, so there are no GT context frames to exclude.
    suite = MetricSuite.from_cfg(cfg, device, curves=("gen", "coarse"))
    # FLOPs are measured once, on episode 0's real rollout (they scale with the clip length and
    # num_denoise_steps, both recorded in the payload's shape block).
    cost: dict = cost_report(model)
    for ep_i in range(n):
        scene_idx = offset + ep_i
        sample = ds[scene_idx]

        if ep_i == 0:
            cost = _measure_episode_cost(
                model,
                sample,
                n_steps,
                wan_shift,
                seed,
                vae_enc,
                vae_dec,
                dtype,
                device,
                ctx_stamp,
                freeze_memory,
                write_policy,
                novel_tau,
                generate_after_turn=generate_after_turn,
            )
            print(f"[retrieval] {format_cost(cost)}")

        out = generate_reverse(
            model,
            sample["full"],
            sample["legs"],
            n_steps=n_steps,
            wan_shift=wan_shift,
            seed=seed,
            vae_enc=vae_enc,
            vae_dec=vae_dec,
            dtype=dtype,
            device=device,
            ctx_stamp=ctx_stamp,
            freeze_memory=freeze_memory,
            write_policy=write_policy,
            novel_tau=novel_tau,
            ctx_teacher_force=ctx_teacher_force,
            generate_after_turn=generate_after_turn,
            mem_translation_scale=mem_translation_scale,
        )
        # The scored span: turn+backward, or backward alone under score_return_only. The videos always
        # keep the turn; the confidence curve is sliced with the metrics so the plots share one x-axis.
        px0, lat0 = (
            return_only_offsets(sample["legs"], out["px_trim"], len(out["fwd_gt"]))
            if score_return_only
            else (0, 0)
        )
        if out["pf_conf"] is not None:
            conf_acc.append(out["pf_conf"][px0:])
        if out["write_frac"] is not None:
            write_fracs.append(out["write_frac"])

        pf_mse, coarse_mse = out["pf_mse"][lat0:], out["coarse_mse"][lat0:]
        gt_v, pred_v, coarse_v = out["gen_gt"][px0:], out["gen_pred"][px0:], out["gen_coarse"][px0:]
        mask_v = None if out["gen_mask"] is None else out["gen_mask"][px0:]

        psnr = psnr_from_mse(float(np.nanmean(pf_mse)))
        psnr_coarse = psnr_from_mse(float(np.nanmean(coarse_mse)))

        # The suite accumulates every episode; only the per-scene files below are capped.
        suite.update_latent("gen", pf_mse)
        suite.update_latent("coarse", coarse_mse)
        m_gen = suite.update_video("gen", pred_v, gt_v, mask_codes=mask_v)
        m_coarse = suite.update_video("coarse", coarse_v, gt_v, mask_codes=mask_v)

        n_ok = 0
        if ep_i < viz_n:
            sdir = retr_dir / f"scene_{scene_idx:03d}"
            sdir.mkdir(parents=True, exist_ok=True)
            report = suite.scene_report(str(sample["scene"]), {"gen": m_gen, "coarse": m_coarse})
            (sdir / "metrics.json").write_text(json.dumps(report, indent=2))

            if save_videos:
                decoded = _scene_videos(out, sample, suite.masked_regions, generate_after_turn, scene_idx)
                n_ok = sum(save_mp4(vid, sdir / f"{nm}.mp4", fps) for nm, vid in decoded.items())

        img_str = (
            ""
            if not m_gen
            else (
                f" | img gen p/s/l={np.nanmean(m_gen['psnr']):.2f}/{np.nanmean(m_gen['ssim']):.3f}/"
                f"{np.nanmean(m_gen['lpips']):.3f} coarse={np.nanmean(m_coarse['psnr']):.2f}/"
                f"{np.nanmean(m_coarse['ssim']):.3f}/{np.nanmean(m_coarse['lpips']):.3f}"
            )
        )

        print(
            f"[retrieval] scene {scene_idx:03d} ({sample['scene']}): "
            f"psnr={psnr:.3f} coarse={psnr_coarse:.3f}{img_str} | {n_ok} videos"
            + ("" if out["write_frac"] is None else f" | written {out['write_frac']:.2f}")
        )

    if n == 0:
        return

    out_dir = retr_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sharded runs save the suite's un-reduced state, to be pooled exactly (FID / FVD cannot be averaged).
    if bool(cfg.get("dump_shard_state", False)):
        torch.save(
            {
                "episodes": list(range(offset, offset + n)),
                "metrics_cfg": OmegaConf.to_container(cfg.get("metrics", None) or {}, resolve=True),
                "suite": suite.state(),
                "num_denoise_steps": n_steps,
                "cost": cost,
                "write_fracs": write_fracs,
                "conf_acc": conf_acc,
                "memory": {
                    "freeze_memory": freeze_memory,
                    "write_policy": write_policy,
                    "novel_tau": novel_tau if write_policy == "novel" else None,
                    "sink_t_mode": getattr(model, "sink_t_mode", None),
                },
            },
            out_dir / "shard_state.pt",
        )

    summary = suite.compute(episodes=n, num_denoise_steps=n_steps)
    summary["cost"] = cost
    summary["peak_vram_gb"] = peak_vram_gb()
    summary["memory"] = {
        "freeze_memory": freeze_memory,
        "write_policy": write_policy,
        "novel_tau": novel_tau if write_policy == "novel" else None,
        "write_frac": float(np.mean(write_fracs)) if write_fracs else None,
        "sink_t_mode": getattr(model, "sink_t_mode", None),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"[retrieval] over {n} episodes ({n_steps}-step):\n{suite.summary_str()}")
    _write_plots(summary, conf_acc, out_dir, n, n_steps)


if __name__ == "__main__":
    main()
