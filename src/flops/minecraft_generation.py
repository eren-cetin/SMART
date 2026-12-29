"""Per-band generation FLOPs of MilliVid, FramePack, Causal (7F) and SMART on the 2048-frame protocol.

Counts the actual rollouts, through the code the evaluation runs, on one episode of the 2048-frame LoopCraft
test set (256 ground-truth context frames, frames [256, 2048) generated, 50 DDIM steps):

  * baselines: upstream ``model.generate`` with ``sampling_steps=1``; every ``denoise`` call is measured
    under FlopCounterMode and scaled x50 (all 50 steps of a rollout step have identical shapes);
  * SMART: ``rollout.millivid.rollout_episode`` with ``num_steps=1``; each ``read_draft`` (the memory rebuilt
    from [0, s) plus the read, once per chunk) is measured as it runs and the Triton GSA recurrence is
    added analytically (``gsa_flops``); each ``ddim_sample_chunk`` is measured and scaled x50.

Frames are attributed by when they are finalized: a band's cumulative cost is everything spent until its
last frame is produced at full resolution (for MilliVid, when its level-0 tokens are denoised), and its
incremental cost is the difference to the previous band; the last band also absorbs any work after the
last frame (MilliVid's overshoot chunk). The VAE (encode the 256 context frames, decode the 1792 generated
ones) is the same encoder and decoder for all four methods and is reported separately.

Run through ``src.flops.mc_rows``, which sets ``CKPT``, ``ROOT`` and ``OUT``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

# Installs the upstream `source` import hook, so it goes before the `source` imports.
import src.tasks.eval_minecraft_baselines as mbs  # isort: skip

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from source.dataset import get_dataset, to_device
from source.strategy import DENOISED
from torch.utils.data import default_collate

import src.inference.rollout.millivid as mv  # the module whose read_draft / ddim_sample_chunk the rollout calls
from src.data.dataset_minecraft import build_minecraft_dataloaders
from src.diffusion.noise_schedule import build_noise_schedule
from src.model.dit import build_dit
from src.model.memory.frozen import load_frozen_memory
from src.model.vae.vae_utils import vae_encode, vae_from_cfg
from src.utils.checkpoint import load_checkpoint
from src.utils.model_cost import gsa_flops, measure_flops
from src.visualization.eval_videos import decode_latents_to_video

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data/loopcraft/eval/2048x256x256"
# The checkpoint the table's scores come from: a slim file, or <run>/checkpoints/<name>.pt of a training run.
CKPT = REPO / "checkpoints/minecraft/dit.pt"
FIRST, TOTAL, STEPS = 256, 2048, 50
BANDS = ((1, 64), (65, 256), (257, 768), (769, 1792))  # 1-indexed from the first generated frame
OUT = REPO / "outputs/pflops/mc_generation.json"
DEVICE, DTYPE = "cuda", torch.bfloat16


def compose_cfg(name: str, overrides: list[str]):
    """Compose and resolve a config from ``configs/`` without leaving Hydra initialised."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        cfg = compose(config_name=name, overrides=overrides)
    OmegaConf.resolve(cfg)
    GlobalHydra.instance().clear()
    return cfg


def band_costs(events: list[tuple[int, list[int]]]) -> dict:
    """Return per-band totals from ``events``, the ``(flops, frames finalized)`` calls in execution order."""
    cum, done_at = 0, {}
    assert all(f is not None for f, _ in events), "a FLOP measurement failed (see [model-cost] lines)"
    for flops, frames in events:
        cum += flops
        for f in frames:
            done_at.setdefault(int(f), cum)
    total = cum
    out, prev = {}, 0
    for i, (lo, hi) in enumerate(BANDS):
        last = FIRST + hi - 1
        end = (
            total if i == len(BANDS) - 1 else done_at.get(last, done_at[max(k for k in done_at if k <= last)])
        )
        out[f"{lo}-{hi}"] = {"incremental": end - prev, "cumulative": end}
        prev = end
    missing = [f for f in range(FIRST, TOTAL) if f not in done_at]
    return {"bands": out, "total": total, "frames_never_finalized": missing}


def one_episode():
    """Return the evaluation config and the first episode of the test set."""
    cfg = compose_cfg(
        "eval/minecraft_generation",
        [
            f"run_dir={CKPT.parent}",
            "data=loopcraft_pixel_256_test2048",
            f"data.roots=[{ROOT}]",
            f"data.eval_roots=[{ROOT}]",
        ],
    )
    _, _, ds = build_minecraft_dataloaders(
        cfg.data, seed=42, train_batch_size=1, num_eval=1, split="eval_stream"
    )
    return cfg, next(iter(ds))


@torch.no_grad()
def vae_cost(cfg, sample) -> dict:
    """Measure the per-frame VAE encode and decode on 16 frames and scale them to the protocol."""
    vae_enc, vae_dec = vae_from_cfg(cfg.vae)
    img = sample["image"][:16].to(DEVICE)
    h: dict = {}
    enc, _ = measure_flops(lambda: h.setdefault("lat", vae_encode(vae_enc, img[None])))  # noqa: F821
    dec, _ = measure_flops(lambda: decode_latents_to_video(h["lat"].to(DTYPE), vae_dec))  # noqa: F821
    per_enc, per_dec = enc / 16, dec / 16
    gen = {f"{lo}-{hi}": per_dec * (hi - lo + 1) for lo, hi in BANDS}
    del vae_enc, vae_dec
    torch.cuda.empty_cache()
    return {
        "encode_per_frame": per_enc,
        "decode_per_frame": per_dec,
        "context_encode": per_enc * FIRST,
        "decode_per_band": gen,
        "episode_total": per_enc * FIRST + per_dec * (TOTAL - FIRST),
    }


@torch.no_grad()
def baseline_costs(sample) -> dict:
    """Trace the upstream rollout of every baseline method and return its per-band FLOPs."""
    root = ROOT
    cfg = compose_cfg(
        "eval/minecraft_baselines",
        ["data=loopcraft_pixel_256_test2048", f"data.roots=[{root}]", f"data.eval_roots=[{root}]",
         "test_num_frames=2048", "sampling_steps=1", "batch_size=1", f"episode_map={root / 'scene_keys.json'}"],
    )  # fmt: skip
    tmp = Path(tempfile.mkdtemp(prefix="genflops-"))
    lat_dir, ws = tmp / "latents", tmp / "ws"
    lat_dir.mkdir(parents=True)
    ws.mkdir(parents=True)
    key = "000/000"
    enc_cfg = mbs.compose_upstream(cfg, cfg.methods["millivid"], lat_dir).model
    encoder = mbs.load_encoder(enc_cfg, Path(cfg.ckpt_dir) / cfg.decoder)
    mbs.write_pyramid(
        encoder,
        sample["image"].to(DEVICE),
        sample["action"].argmax(-1).float(),
        lat_dir / f"{key}.pyramid",
        1024,
    )
    (lat_dir / "index.json").write_text(json.dumps({key: TOTAL}))
    del encoder
    torch.cuda.empty_cache()

    results = {}
    for m in cfg.methods:
        ev = mbs.build_evaluator(cfg, m, lat_dir, ws)
        ev.dataset = get_dataset(ev.cfg.dataset, ev.cfg.split)
        (idx,) = mbs.resolve_keys(ev.dataset, [key])
        model = ev._model
        calls: list = []
        orig = model.denoise
        universal = m != "framepack"

        def wrapped(*a, **k):
            h: dict = {}
            fl, _ = measure_flops(lambda: h.setdefault("out", orig(*a, **k)))  # noqa: B023
            if universal:  # noqa: B023
                meta = a[1]
                roles, ind = meta["roles"][0], meta["indices"][0]
                den = roles == DENOISED
                frames = ind[den & (ind[:, 1] == 0)][:, 0].unique().tolist()
                calls.append((fl, frames, int(ind.shape[0])))  # noqa: B023
            else:
                calls.append((fl, None, int(a[0].shape[1])))  # noqa: B023
            return h["out"]

        model.denoise = wrapped
        t0 = time.time()
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            batch = to_device(default_collate([ev.dataset[idx]]), model.device)
            model.generate(batch)
        nd = int(model.cfg.num_denoised_frames) if not universal else None
        events = []
        for i, (fl, frames, _) in enumerate(calls):
            if not universal:
                frames = list(range(FIRST + i * nd, min(TOTAL, FIRST + (i + 1) * nd)))
            events.append((fl * STEPS, frames))
        res = band_costs(events)
        res.update(
            rollout_steps=len(calls),
            forwards=len(calls) * STEPS,
            flops_per_forward_min=min(c[0] for c in calls),
            flops_per_forward_max=max(c[0] for c in calls),
            tokens_or_frames_per_forward=sorted({c[2] for c in calls}),
            wall_s=round(time.time() - t0, 1),
        )
        results[m] = res
        print(
            f"[genflops] {m}: {len(calls)} rollout steps, total {res['total'] / 1e12:.1f} TFLOPs ({res['wall_s']} s)",
            flush=True,
        )
        del ev, model, batch
        torch.cuda.empty_cache()
    shutil.rmtree(tmp, ignore_errors=True)
    return results


@torch.no_grad()
def smart_cost(cfg, sample) -> dict:
    """Trace SMART's rollout as scored (memory rebuilt at every chunk) and return its per-band FLOPs."""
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

    tpf = int(getattr(ssm, "pool_K", None) or 1)
    reads, dits = [], []
    orig_rd, orig_dd = mv.read_draft, mv.ddim_sample_chunk

    def rd(*a, **k):
        h: dict = {}
        fl, _ = measure_flops(lambda: h.setdefault("out", orig_rd(*a, **k)))
        s, n_g = int(a[4]), int(a[5])
        gsa = gsa_flops(
            s * tpf,
            n_g * tpf,
            ssm.num_layers,
            ssm.num_heads,
            ssm.head_dim,
            ssm.num_slots,
            value_dim=getattr(ssm, "value_dim", None),
            write_chunk_size=64,
            read_chunk_size=64,
        )
        reads.append((s, n_g, fl, gsa))
        return h["out"]

    def dd(*a, **k):
        h: dict = {}
        fl, _ = measure_flops(lambda: h.setdefault("out", orig_dd(*a, **k)))
        dits.append((int(a[6]), fl))
        return h["out"]

    mv.read_draft, mv.ddim_sample_chunk = rd, dd
    t0 = time.time()
    try:
        mv.rollout_episode(
            model,
            ssm,
            schedule,
            latents,
            actions,
            c2w,
            K,
            int(run_cfg.model.num_context_frames),
            int(run_cfg.model.num_gen_frames),
            FIRST,
            1,
            0,
            run_cfg.model,
            DTYPE,
        )
    finally:
        mv.read_draft, mv.ddim_sample_chunk = orig_rd, orig_dd
    events, s0 = [], FIRST
    for (s, n_g, fl_r, gsa), (n_g2, fl_d) in zip(reads, dits, strict=False):
        assert s == s0 and n_g == n_g2, (s, s0, n_g, n_g2)
        events.append((fl_r + gsa + fl_d * STEPS, list(range(s, s + n_g))))
        s0 += n_g
    res = band_costs(events)
    res.update(
        chunks=len(events),
        dit_forwards=len(dits) * STEPS,
        dit_flops_per_forward=sorted({d[1] for d in dits}),
        ssm_read_aten_total=sum(r[2] for r in reads),
        ssm_gsa_analytic_total=sum(r[3] for r in reads),
        ssm_read_first_last=[
            {"s": reads[0][0], "aten": reads[0][2], "gsa": reads[0][3]},
            {"s": reads[-1][0], "aten": reads[-1][2], "gsa": reads[-1][3]},
        ],
        dit_total=sum(d[1] for d in dits) * STEPS,
        wall_s=round(time.time() - t0, 1),
    )
    print(
        f"[genflops] smart: {len(events)} chunks, total {res['total'] / 1e12:.1f} TFLOPs ({res['wall_s']} s)",
        flush=True,
    )
    return res


def main() -> None:
    """Measure the VAE, SMART and the baselines on one episode and write ``OUT``."""
    cfg, sample = one_episode()
    print(f"[genflops] episode {sample['scene']} ({sample['image'].shape[0]} frames)", flush=True)
    out = {
        "protocol": {
            "context": FIRST,
            "total_frames": TOTAL,
            "ddim_steps": STEPS,
            "episode": str(sample["scene"]),
            "bands": [list(b) for b in BANDS],
        }
    }
    out["vae"] = vae_cost(cfg, sample)
    print(f"[genflops] vae: {out['vae']['episode_total'] / 1e12:.2f} TFLOPs per episode", flush=True)
    out["smart"] = smart_cost(cfg, sample)
    out.update(baseline_costs(sample))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"[genflops] wrote {OUT}")
    print(
        "band\t"
        + "\t".join(["full_res", "framepack", "millivid", "smart"])
        + "\t(TFLOPs, model only; incremental / cumulative)"
    )
    for lo, hi in BANDS:
        lab = f"{lo}-{hi}"
        print(
            lab
            + "\t"
            + "\t".join(
                f"{out[m]['bands'][lab]['incremental'] / 1e12:.1f}/{out[m]['bands'][lab]['cumulative'] / 1e12:.1f}"
                for m in ("full_res", "framepack", "millivid", "smart")
            )
        )
