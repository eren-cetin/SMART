"""Measure the per-channel latent statistics of a (finetuned) Wan-VAE encoder.

``LATENT_MEAN`` / ``LATENT_STD`` (``src/model/vae/latent_stats.py``) whiten the encoder's ``mu``
for the diffusion model. They are empirical statistics of the stock encoder, so finetuning the
encoder invalidates them: latents stop coming out at unit scale, and every downstream model that
assumes normalized inputs is fed a shifted distribution.

This encodes real frames through the raw encoder, accumulates per-channel mean/std of the
un-whitened ``mu``, and prints replacement constants plus what the current constants produce on
this encoder.

Run (needs a GPU):
    python -m src.model.vae.measure_latent_stats --scenes 64
    python -m src.model.vae.measure_latent_stats --vae-path <ckpt.pt> --scenes 128
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO = str(Path(__file__).resolve().parents[3])  # repo root (this file is src/model/vae/<name>.py)


def _fmt(name: str, vals: list[float], per_line: int = 8) -> str:
    """Format a channel vector as a paste-ready Python tuple literal."""
    rows = [", ".join(f"{v:.4f}" for v in vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    body = "\n    ".join(r + "," for r in rows)
    return f"{name} = (\n    {body}\n)  # fmt: skip"


@torch.no_grad()
def measure(vae, loader, scale, n_scenes: int, device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Accumulate per-channel mean/std of the un-whitened ``mu`` over ``n_scenes`` windows.

    Sums and sums-of-squares are kept in float64: the latents run to |mu| ~ 3 over millions of
    elements, where float32 accumulation loses meaningful precision in the second moment.

    Returns:
        ``(mean, std, n_windows)`` with per-channel tensors of length ``z_dim``.
    """
    from src.model.vae.trainable import encode_mu_logvar

    tot = torch.zeros(vae.z_dim, dtype=torch.float64, device=device)
    tot_sq = torch.zeros(vae.z_dim, dtype=torch.float64, device=device)
    count = 0
    seen = 0

    for batch in loader:
        frames = batch["image"].to(device, torch.float32)
        x = frames.movedim(2, 1).mul(2.0).sub(1.0)  # (B, 3, T, H, W) in [-1, 1]
        _, mu_raw, _ = encode_mu_logvar(vae, x, scale)

        m = mu_raw.double()  # (B, C, T', H, W)
        tot += m.sum(dim=(0, 2, 3, 4))
        tot_sq += m.pow(2).sum(dim=(0, 2, 3, 4))
        count += m.numel() // m.shape[1]
        seen += m.shape[0]
        print(f"  {seen}/{n_scenes} windows", end="\r", flush=True)
        if seen >= n_scenes:
            break

    mean = tot / count
    std = (tot_sq / count - mean.pow(2)).clamp_min(0).sqrt()
    return mean.float().cpu(), std.float().cpu(), seen


def main() -> None:
    """Encode real maze windows and report replacement whitening constants."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vae-path", default=None, help="checkpoint to measure; default = the encode config's")
    ap.add_argument("--scenes", type=int, default=64, help="windows to accumulate over")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-views", type=int, default=None, help="frames per window; default = encode config")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. data=maze_pixel_clean")
    args = ap.parse_args()

    from src.model.vae.trainable import LATENT_MEAN, LATENT_STD, build_trainable_vae, latent_scale

    # Compose the encode config so roots / num_views match the dataset this will be used to build.
    initialize_config_dir(config_dir=f"{REPO}/configs", version_base=None).__enter__()
    cfg = compose(config_name="data_prep/encode_maze", overrides=args.overrides)
    OmegaConf.resolve(cfg)
    if args.num_views is not None:
        cfg.data.num_views = args.num_views

    vae_path = args.vae_path or str(cfg.vae_path)
    print(f"vae      : {vae_path}")
    print(f"window   : {cfg.data.num_views} frames | scenes {args.scenes} | batch {args.batch_size}\n")

    vae = build_trainable_vae(
        OmegaConf.create({"vae_path": vae_path, "z_dim": 16, "train_encoder": True, "train_decoder": True})
    )
    vae = vae.to(args.device).eval().requires_grad_(False)
    scale = latent_scale(args.device)

    from src.data import build_world_dataloaders

    loader, _, _ = build_world_dataloaders(cfg.data, seed=0, train_batch_size=args.batch_size)
    mean, std, n = measure(vae, loader, scale, args.scenes, args.device)

    old_m = torch.tensor(LATENT_MEAN)
    old_s = torch.tensor(LATENT_STD)
    # What the current constants produce on this encoder. Whitening is (mu - old_m) / old_s, so a
    # correctly-calibrated pair lands at mean 0 / std 1; the drift from that is the staleness.
    w_mean = (mean - old_m) / old_s
    w_std = std / old_s

    print(f"\nmeasured over {n} windows\n")
    print(
        f"{'ch':>3} {'mean':>9} {'std':>9} | {'old_mean':>9} {'old_std':>9} | "
        f"{'whitened mu':>11} {'whitened sd':>11}"
    )
    for c in range(len(mean)):
        print(
            f"{c:>3} {mean[c]:>9.4f} {std[c]:>9.4f} | {old_m[c]:>9.4f} {old_s[c]:>9.4f} | "
            f"{w_mean[c]:>11.4f} {w_std[c]:>11.4f}"
        )

    print(
        f"\nstaleness of the current constants: |whitened mean| max {w_mean.abs().max():.4f} "
        f"(want ~0), whitened std in [{w_std.min():.4f}, {w_std.max():.4f}] (want ~1)"
    )
    print("\n# --- paste into the LATENT_MEAN / LATENT_STD definitions ---")
    print(_fmt("LATENT_MEAN", mean.tolist()))
    print(_fmt("LATENT_STD", std.tolist()))


if __name__ == "__main__":
    main()
