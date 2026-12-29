"""Pieces the trainers' ``evaluate()`` functions share: the denoising score, the decoder, the panels, the log."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import wandb
from torch import Tensor

from src.data.frames import pix_to_lat
from src.metrics.psnr import psnr_from_mse
from src.model.vae.vae_utils import _get_vae_decoder
from src.training.noising import build_noisy_gen
from src.visualization.topdown_maze_map import render_topdown_from_poses

T_FIXED = (0.25, 0.5, 0.75)  # fixed noise levels: a PSNR-vs-t curve, comparable across steps
X0_VIZ_T = 0.5  # which of T_FIXED gets a decoded reconstruction video


class X0Scores:
    """The single-pass denoising score of an eval: x0 MSE at each scene's seeded level and at ``T_FIXED``.

    Raw velocity MSE is comparable neither across noise levels nor across schedules, so the prediction is
    scored as the ``x0`` it implies.
    """

    def __init__(self):
        self.mse_sum, self.mse_cnt = 0.0, 0
        self.mse_t = {tf: [0.0, 0] for tf in T_FIXED}

    def score(self, denoise: Callable[[Tensor], Tensor], t_gen: Tensor, gt: Tensor) -> tuple[Tensor, Tensor]:
        """Score one scene.

        Args:
            denoise: Maps noise levels shaped like ``t_gen`` to the fp32 ``x0`` estimate of one forward at
                those levels. It is called for ``t_gen`` first, then for each fixed level in order, so a
                seeded generator inside it draws the same noise at every eval.
            t_gen: The scene's seeded noise levels.
            gt: The clean generation frames.

        Returns:
            ``(x0, x0_viz)``: the estimates at ``t_gen`` and at ``X0_VIZ_T``.
        """
        x0 = denoise(t_gen)
        self.mse_sum += float((x0 - gt).pow(2).mean())
        self.mse_cnt += 1

        x0_viz = None
        for tf in T_FIXED:
            x0_f = denoise(torch.full(t_gen.shape, tf, device=t_gen.device))
            self.mse_t[tf][0] += float((x0_f - gt).pow(2).mean())
            self.mse_t[tf][1] += 1
            if tf == X0_VIZ_T:
                x0_viz = x0_f

        return x0, x0_viz

    def log(self, prefix: str) -> dict[str, float]:
        """Return ``{prefix}/mse_x0``, ``psnr_x0`` and ``psnr_x0_t{25,50,75}``."""
        mmse = self.mse_sum / max(1, self.mse_cnt)
        log = {f"{prefix}/mse_x0": mmse, f"{prefix}/psnr_x0": psnr_from_mse(mmse)}
        for tf, (s_, c_) in self.mse_t.items():
            if c_:
                log[f"{prefix}/psnr_x0_t{int(tf * 100)}"] = psnr_from_mse(s_ / c_)

        return log


def rf_x0(model, latents: Tensor, c2w_norm: Tensor, K: Tensor, chunk_n: int, gen, dtype, t: Tensor) -> Tensor:
    """Return the ``x0`` a camera-conditioned DiT implies from one forward at the levels ``t``.

    Noises the generation frames with the seeded generator ``gen`` and reparameterizes the predicted
    velocity under rectified flow, ``x0 = noisy - t * v``. Bind everything but ``t`` to get the
    ``denoise`` of :meth:`X0Scores.score`.
    """
    noisy, _v_target, t_frame = build_noisy_gen(latents, t, chunk_n, generator=gen)
    with torch.autocast("cuda", dtype=dtype):
        v_pred = model(latents, c2w_norm, K, noisy.to(dtype), t)

    return noisy.float() - t_frame[..., None, None, None] * v_pred.float()


def eval_decoder(cfg):
    """Return the VAE decoder ``cfg.evaluate`` names (its path and latent statistics)."""
    return _get_vae_decoder(
        cfg.evaluate.get("vae_path", None),
        mean=cfg.evaluate.get("latent_mean", None),
        std=cfg.evaluate.get("latent_std", None),
    )


def map_panel(sample: dict, num_latent: int, num_pixel: int) -> np.ndarray | None:
    """Render the top-down maze panel of one scene on the decoded timeline.

    Uses the maze layout and agent pose baked into the shards, re-indexed onto the ``num_pixel`` decoded
    frames so the panels stay in sync. Best-effort: returns None (and says why) when the sample lacks
    the poses or the render fails.
    """
    try:
        if "agent_pos" not in sample or "maze_layout" not in sample:
            raise KeyError("sample has no agent_pos/maze_layout (re-encode the dataset)")

        maze = render_topdown_from_poses(
            np.asarray(sample["maze_layout"]),
            np.asarray(sample["agent_pos"]),
            np.asarray(sample["agent_dir"]),
            num_latent,
            size=256,
        )
        return maze[pix_to_lat(num_pixel, num_latent)]
    except Exception as e:  # noqa: BLE001 -- map panel is best-effort
        print(f"  [eval viz] map skipped: {e}")
        return None


def video_log(prefix: str, decoded: dict) -> dict:
    """Return the decoded videos as ``{prefix}_vis/<name>`` wandb videos."""
    return {f"{prefix}_vis/{name}": wandb.Video(vid, fps=8, format="mp4") for name, vid in decoded.items()}
