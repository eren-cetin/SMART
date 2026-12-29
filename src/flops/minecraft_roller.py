"""Per-band generation FLOPs of SMART on the 2048-frame protocol with the memory carried across chunks.

Mirrors ``minecraft_generation.smart_cost`` (same episode, same band attribution, DiT measured at one DDIM step
and scaled x50), but runs ``rollout_episode(roller=True, roller_hoist=True)``: addresses hoisted once, the context
written once, then per chunk one read and one advance over the new frames instead of a rebuild from ``[0, s)``.
Each ``hoist`` / ``advance`` / ``read`` of the ``CoarseRoller`` is measured under FlopCounterMode, and the Triton
GSA recurrence is added for the tokens that call pushes through the chunked kernel.

Run through ``src.flops.mc_rows``, which sets ``CKPT``, ``ROOT``, ``REBUILD`` and ``OUT``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

import src.configuration.resolvers  # noqa: F401
import src.inference.rollout.millivid as mv  # the module whose CoarseRoller / ddim_sample_chunk the rollout calls
from src.data.dataset_minecraft import build_minecraft_dataloaders
from src.diffusion.noise_schedule import build_noise_schedule
from src.model.dit import build_dit
from src.model.memory.frozen import load_frozen_memory
from src.model.vae.vae_utils import vae_encode, vae_from_cfg
from src.utils.checkpoint import load_checkpoint
from src.utils.model_cost import gsa_flops, measure_flops

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data/loopcraft/eval/2048x256x256"
# The checkpoint the table's scores come from: a slim file, or <run>/checkpoints/<name>.pt of a training run.
CKPT = REPO / "checkpoints/minecraft/dit.pt"
FIRST, TOTAL, STEPS = 256, 2048, 50
BANDS = ((1, 64), (65, 256), (257, 768), (769, 1792))
REBUILD = REPO / "outputs/pflops/mc_generation.json"
OUT = REPO / "outputs/pflops/mc_roller.json"
DEVICE, DTYPE = "cuda", torch.bfloat16


def band_costs(events: list[tuple[int, list[int]]]) -> dict:
    """Return per-band totals as ``minecraft_generation`` does: all work until the band's last frame."""
    cum, done_at = 0, {}
    for flops, frames in events:
        cum += flops
        for f in frames:
            done_at.setdefault(int(f), cum)
    out, prev = {}, 0
    for i, (lo, hi) in enumerate(BANDS):
        last = FIRST + hi - 1
        end = cum if i == len(BANDS) - 1 else done_at.get(last, done_at[max(k for k in done_at if k <= last)])
        out[f"{lo}-{hi}"] = {"incremental": end - prev, "cumulative": end}
        prev = end
    return {"bands": out, "total": cum}


@torch.no_grad()
def main() -> None:
    """Trace SMART's rollout with the carried memory on one episode and write ``OUT``."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        cfg = compose(
            config_name="eval/minecraft_generation",
            overrides=[
                f"run_dir={CKPT.parent}",
                "data=loopcraft_pixel_256_test2048",
                f"data.roots=[{ROOT}]",
                f"data.eval_roots=[{ROOT}]",
            ],
        )
    OmegaConf.resolve(cfg)
    _, _, ds = build_minecraft_dataloaders(
        cfg.data, seed=42, train_batch_size=1, num_eval=1, split="eval_stream"
    )
    sample = next(iter(ds))

    sd, run_cfg, _ = load_checkpoint(CKPT)
    OmegaConf.resolve(run_cfg)
    model = build_dit(run_cfg, arch=str(run_cfg.model.get("arch", "minecraft_dit"))).to(DEVICE, DTYPE)
    model.load_state_dict(sd, strict=True)
    model.eval()
    ssm = load_frozen_memory(run_cfg, DEVICE, DTYPE)
    schedule = build_noise_schedule(run_cfg.train.get("noise_schedule", None))
    vae_enc, _ = vae_from_cfg(cfg.vae)

    img = sample["image"].to(DEVICE, DTYPE)
    c2w = sample["extrinsics"][None].to(DEVICE, torch.float32)
    c2w = torch.linalg.inv(c2w[:, 0:1]) @ c2w
    K = sample["intrinsics"][None].to(DEVICE, torch.float32)
    actions = mv.actions_from_onehot(sample["action"], DEVICE)[None]
    latents = vae_encode(vae_enc, img[None]).to(DTYPE)
    del vae_enc
    torch.cuda.empty_cache()

    tpf = int(ssm.pool_K)
    dims = (ssm.num_layers, ssm.num_heads, ssm.head_dim, ssm.num_slots)
    vdim = getattr(ssm, "value_dim", None)
    events: list[tuple[int, list[int]]] = []  # execution order: (flops, frames finalized by it)
    log = {"hoist": 0, "advance_aten": 0, "advance_gsa": 0, "read_aten": 0, "read_gsa": 0, "dit": 0}
    orig_roller, orig_dd = mv.CoarseRoller, mv.ddim_sample_chunk

    class MeasuredRoller(orig_roller):
        """``CoarseRoller`` whose hoist, advance and read record their FLOPs."""

        def hoist(self, c2w_, K_, block: int = 256) -> None:
            fl, _ = measure_flops(lambda: orig_roller.hoist(self, c2w_, K_, block))
            log["hoist"] += fl
            events.append((fl, []))

        def advance(self, lat_new, c2w_, K_) -> None:
            n = int(lat_new.shape[1])
            fl, _ = measure_flops(lambda: orig_roller.advance(self, lat_new, c2w_, K_))
            chunk = 64 if self.use_chunk else None
            gsa = gsa_flops(n * tpf, 0, *dims, value_dim=vdim, write_chunk_size=chunk, read_chunk_size=chunk)
            log["advance_aten"] += fl
            log["advance_gsa"] += gsa
            events.append((fl + gsa, []))

        def read(self, n_read, c2w_, K_, return_conf=False):
            h: dict = {}
            fl, _ = measure_flops(
                lambda: h.setdefault("out", orig_roller.read(self, n_read, c2w_, K_, return_conf))
            )
            chunk = 64 if self.use_chunk else None
            gsa = gsa_flops(
                0, n_read * tpf, *dims, value_dim=vdim, write_chunk_size=chunk, read_chunk_size=chunk
            )
            log["read_aten"] += fl
            log["read_gsa"] += gsa
            events.append((fl + gsa, []))
            return h["out"]

    def dd(*a, **k):
        h: dict = {}
        fl, _ = measure_flops(lambda: h.setdefault("out", orig_dd(*a, **k)))
        log["dit"] += fl * STEPS
        s = sum(len(f) for _, f in events) + FIRST  # frames finalized so far mark this chunk's start
        events.append((fl * STEPS, list(range(s, s + int(a[6])))))
        return h["out"]

    mv.CoarseRoller, mv.ddim_sample_chunk = MeasuredRoller, dd
    t0 = time.time()
    try:
        mv.rollout_episode(
            model, ssm, schedule, latents, actions, c2w, K, int(run_cfg.model.num_context_frames),
            int(run_cfg.model.num_gen_frames), FIRST, 1, 0, run_cfg.model, DTYPE, roller=True, roller_hoist=True,
        )  # fmt: skip
    finally:
        mv.CoarseRoller, mv.ddim_sample_chunk = orig_roller, orig_dd
    assert sum(len(f) for _, f in events) == TOTAL - FIRST, "every generated frame must be finalized once"

    res = band_costs(events) | {
        "breakdown": log,
        "wall_s": round(time.time() - t0, 1),
        "episode": str(sample["scene"]),
    }
    rebuild = json.loads(REBUILD.read_text())
    res["rebuild_smart"] = {"bands": rebuild["smart"]["bands"], "total": rebuild["smart"]["total"]}
    res["vae"] = rebuild["vae"]
    OUT.write_text(json.dumps(res, indent=2))
    print(f"[roller-flops] total {res['total'] / 1e15:.3f} PF (rebuild {res['rebuild_smart']['total'] / 1e15:.3f} PF)"
          f" | " + " ".join(f"{k} {v / 1e12:.1f}T" for k, v in log.items()), flush=True)  # fmt: skip
    for lo, hi in BANDS:
        lab = f"{lo}-{hi}"
        print(f"[roller-flops] {lab}\tcumulative {res['bands'][lab]['cumulative'] / 1e15:.3f} PF\trebuild "
              f"{res['rebuild_smart']['bands'][lab]['cumulative'] / 1e15:.3f} PF", flush=True)  # fmt: skip
