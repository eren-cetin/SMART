"""Memory Maze generation table: per-episode FLOPs of each row, traced over the whole episode by component.

Runs the rollout function of each row on episode 0 of the retrieval set, batch 1, under ``counter.Ledger``.
Methods:

  smart_table           SMART (the maze DiT and the memory its config names) with the table's convention: DiT
                        generation keys sliced to the window, the memory carried across chunks (CoarseRoller)
  smart_deployed        the same model on the path the scored evaluation runs: the full cache masked to the
                        window and the memory rebuilt from [0, s) at every chunk
  smart_table_postturn  smart_table with the turn leg given, generating only the return leg like the causal rows
  causal100f            Causal (100F): context window of 25 latent frames, rolling cache
  causalfull            Causal (Full): full-history cache

Usage (needs a GPU, from the repo root; ``scripts/flops/maze.sh`` wraps it):
  python -m src.flops.maze_rows <method> [201 401 801 1601] [--data DIR] [--vae PATH] [--ckpt PATH] [--memory PATH]
      [--out DIR]
Output: <out>/maze_<method>.json, updated after every length. <out> defaults to $FLOPS_OUT, else outputs/pflops.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

import src.configuration.resolvers  # noqa: F401
from src.flops.counter import Ledger
from src.tasks.reversal_common import PixelReversalDataset
from src.utils.checkpoint import load_checkpoint

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data/maze/eval"
# The maze VAE, passed explicitly because the vae_path stored in a run config may not exist on this machine.
VAE = REPO / "checkpoints/maze/vae.pt"
OUT_DIR = Path(os.environ.get("FLOPS_OUT") or REPO / "outputs/pflops")
DEVICE, DTYPE = "cuda", torch.bfloat16
# The default checkpoints of each row. --ckpt / --memory take a slim file or <run>/checkpoints/<name>.pt.
SMART = REPO / "checkpoints/maze/dit.pt"
PD1 = REPO / "checkpoints/maze/memory_pd1.pt"
CAUSAL = {
    "causal100f": (REPO / "checkpoints/baselines/causal_100f.pt", 25),
    "causalfull": (REPO / "checkpoints/baselines/causal_full.pt", None),
}


def tag_vae(L: Ledger, mod) -> None:
    """Tag the module's VAE calls: the encode, then the decodes in call order (output first, later diagnostic)."""
    L.tagged(mod, "vae_encode", "vae_encode")
    n = {"dec": 0}

    def wrap(orig):
        def f(lat, dec, *a, **k):
            if dec is None:  # GT pass-through, no compute
                return orig(lat, dec, *a, **k)
            n["dec"] += 1
            with L.tag("vae_decode_output" if n["dec"] == 1 else "vae_decode_diagnostic"):
                return orig(lat, dec, *a, **k)

        return f

    L.patch(mod, "decode_uint8", wrap)


def run_smart(
    lengths,
    data: Path,
    vae: Path,
    table: bool,
    after_turn: bool = False,
    ckpt: Path = SMART,
    memory: Path = PD1,
) -> dict:
    """Yield ``(length, report)`` for the SMART row.

    Args:
        lengths: Retrieval-set lengths to trace.
        data: Parent folder of the ``<L>x64x64`` retrieval sets.
        vae: The maze VAE checkpoint.
        table: Count the table's convention (sliced cache, carried memory), not the scored rollout's path.
        after_turn: Give the turn leg and generate only the return leg.
        ckpt: The DiT checkpoint.
        memory: The memory checkpoint.

    Yields:
        ``(length, report)`` per length.
    """
    import src.inference.rollout.reverse as retr  # the module whose vae_encode / decode_uint8 the rollout calls
    from src.flops.maze_smart import CountedRoller, load, set_path

    # The default memory is the one the DiT config names.
    model, cam, wan_shift, seed, vae_enc, vae_dec = load(ckpt, memory, vae, DEVICE, DTYPE)
    set_path(model, table)
    out = {}
    for L_ in lengths:
        sample = PixelReversalDataset(data / f"{L_}x64x64", max_episodes=1, **cam)[0]
        reader0 = model.coarse_chunk
        counted = CountedRoller() if table else None
        if table:
            model.coarse_chunk = counted  # the DiT's own reader takes precedence over the module-level one
        t0 = time.time()
        try:
            with Ledger() as L, torch.no_grad():
                tag_vae(L, retr)
                L.tagged(model, "generate_chunk_cached", "dit_gen")
                L.tagged(model, "extend_clean_cache", "dit_cache_build")
                L.tagged(model, "coarse_chunk", "memory")
                r = retr.generate_reverse(
                    model, sample["full"], sample["legs"], n_steps=35, wan_shift=wan_shift, seed=seed,
                    vae_enc=vae_enc, vae_dec=vae_dec, dtype=DTYPE, device=DEVICE, generate_after_turn=after_turn,
                )  # fmt: skip
        finally:
            model.coarse_chunk = reader0
        rep = L.report()
        rep["seconds"] = round(time.time() - t0, 1)
        rep["generated_latent_frames"] = int(len(r["pf_mse"]))
        rep["generated_pixel_frames"] = int(r["gen_pred"].shape[0])
        rep["context_pixel_frames"] = int(r["fwd_gt"].shape[0])
        if table:
            rep["roller_written_frames"] = int(counted.roller.s)
        out[str(L_)] = rep
        yield L_, rep


def run_causal(lengths, data: Path, vae: Path, which: str, ckpt: Path | None = None):
    """Yield ``(length, report)`` for a causal baseline row (``which``: ``causal100f`` or ``causalfull``).

    ``ckpt`` replaces the row's default checkpoint (None keeps it).
    """
    import src.inference.rollout.causal_reverse as rev  # the module whose globals the rollout calls
    import src.tasks.eval_maze_causal as rc
    from src.model.dit import build_dit_causal
    from src.model.vae.vae_utils import vae_from_cfg

    default, win = CAUSAL[which]
    ckpt = ckpt or default
    sd, run_cfg, step = load_checkpoint(ckpt)
    OmegaConf.resolve(run_cfg)
    run_cfg.evaluate.vae_path = str(vae)
    model = build_dit_causal(run_cfg).to(DEVICE, DTYPE)
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.window_w = win
    vae_enc, vae_dec = vae_from_cfg(run_cfg.evaluate)
    eye, fov = rc.RIG_DEFAULTS["maze"]
    cam = {
        "eye_height": float(run_cfg.data.get("eye_height", eye)),
        "fov_vertical_deg": float(run_cfg.data.get("fov_vertical_deg", fov)),
        "height": int(run_cfg.model.latent_h) * 8,
        "width": int(run_cfg.model.latent_w) * 8,
        "pitch_deg": float(run_cfg.data.camera_pitch_deg),  # both causal run configs record it
    }
    roll = {
        "n_steps": 35, "wan_shift": float(run_cfg.train.t_sampling.get("wan_shift", 1.0)), "seed": int(run_cfg.seed),
        "vae_enc": vae_enc, "vae_dec": vae_dec, "dtype": DTYPE, "device": DEVICE, "ctx_residual_t": 0.0,
        "prefill_frames": 48, "turn_in_memory": True, "context_window": win, "rolling_cache": win is not None,
    }  # fmt: skip
    print(f"[maze-rows] {which}: {ckpt} (step {step}) window={win}", flush=True)
    for L_ in lengths:
        sample = PixelReversalDataset(data / f"{L_}x64x64", max_episodes=1, **cam)[0]
        t0 = time.time()
        with Ledger() as L, torch.no_grad():
            tag_vae(L, rev)
            L.tagged(rev, "generate_chunk_rolling", "dit_gen")
            L.tagged(model, "generate_chunk_cached", "dit_gen")
            L.tagged(rev, "extend_clean_cache_windowed", "dit_cache_build")
            L.tagged(model, "extend_clean_cache", "dit_cache_build")
            r = rev.causal_generate_reverse(model, sample["full"], sample["legs"], **roll)
        rep = L.report()
        rep["seconds"] = round(time.time() - t0, 1)
        rep["generated_latent_frames"] = int(len(r["pf_mse"]))
        rep["generated_pixel_frames"] = int(r["gen_pred"].shape[0])
        rep["context_pixel_frames"] = int(r["mem_gt"].shape[0])
        yield L_, rep


def main() -> None:
    """Trace one method at the requested lengths and write its JSON."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "method",
        choices=["smart_table", "smart_deployed", "smart_table_postturn", "causal100f", "causalfull"],
    )
    ap.add_argument("lengths", nargs="*", type=int, default=[201, 401, 801, 1601])
    ap.add_argument("--data", type=Path, default=DATA, help="folder of the <L>x64x64 retrieval sets")
    ap.add_argument("--vae", type=Path, default=VAE, help="maze VAE checkpoint")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="the row's DiT checkpoint (default: its file under checkpoints/); "
        "<run>/checkpoints/<name>.pt for a training run",
    )
    ap.add_argument("--memory", type=Path, default=PD1, help="SMART rows: the memory checkpoint")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    args = ap.parse_args()
    method, lengths = args.method, args.lengths
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"maze_{method}.json"
    res = json.loads(path.read_text()) if path.is_file() else {}
    if method in ("smart_table", "smart_deployed", "smart_table_postturn"):
        # _postturn: the turn leg is given (ground truth in the store and the context) and only the return leg
        # is generated, the causal rows' protocol (turn_in_memory=true). The scored SMART rows generate the
        # turn and the return.
        gen = run_smart(
            lengths,
            args.data,
            args.vae,
            table=method != "smart_deployed",
            after_turn=method.endswith("_postturn"),
            ckpt=args.ckpt or SMART,
            memory=args.memory,
        )
    else:
        gen = run_causal(lengths, args.data, args.vae, method, args.ckpt)
    for L_, rep in gen:
        res[str(L_)] = rep
        path.write_text(json.dumps(res, indent=2))
        comp = "\t".join(f"{k} {v / 1e12:.2f}" for k, v in rep["components"].items())
        print(
            f"[maze-rows] {method} L={L_}\ttotal {rep['total'] / 1e12:.2f} T\tmask-eff {rep['total_mask_effective'] / 1e12:.2f} T"
            f"\tgen {rep['generated_latent_frames']} lat\t{rep['seconds']} s\n\t{comp}\n\textra {rep['extra_kernels']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
