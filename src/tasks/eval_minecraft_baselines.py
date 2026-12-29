"""Score the MilliVid / FramePack / full-res rollout baselines with this repo's metric suite.

Generation is upstream's, unmodified: ``Evaluator.evaluate_example`` -> ``model.test_step`` ->
``generate`` + ``decoder.decode_video``, on batches built by upstream's own ``latents_universal`` /
``latents_dense`` datasets. Only the ``Benchmarker`` is swapped for :class:`_FrameSink`, and the frames
it collects are scored by :class:`MetricSuite` + :class:`BandFrechet` exactly as
:mod:`src.tasks.eval_minecraft_generation` scores the Minecraft DiT (same episodes, GT pixels, decode
chain and bands; scene ``0000xyz`` is upstream key ``000/xyz``).

Context: every frame of the episode is encoded as upstream's autoencoder ``test_step`` does (1024-frame
chunks under bf16 autocast, all four levels) and written as a ``.pyramid`` under ``tmp_root``.

Known upstream behaviour, kept as is: FramePack never generates frame 2047 (1792 % 3 = 1) and decodes it
from a zero latent; MilliVid's last chunk plans past frame 2047 with unseeded random actions.

Each run appends a segment ``<out_dir>/shard<i>of<k>/seg<n>.pt`` (per-frame curves + additive Frechet
statistics), rewritten after every batch; a relaunch skips finished batches.

Usage:
  bash scripts/minecraft/baselines/millivid_eval.sh
  python -m src.tasks.eval_minecraft_baselines shard_id=0 num_shards=12
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from torch import nn

REPO = Path(__file__).resolve().parents[2]
MILLIVID_ROOT = REPO / "src" / "external" / "millivid"
if str(MILLIVID_ROOT) not in sys.path:
    sys.path.insert(0, str(MILLIVID_ROOT))

# Upstream runs with jaxtyping/beartype checks on `source`; the hook must be live before its first import.
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook("source", "beartype.beartype"):
    from source.components.action_encoder import ActionEncoder
    from source.config import get_typed_config
    from source.dataset import get_dataset
    from source.dataset.format_pyramid import save_pyramid
    from source.evaluator import Evaluator, EvaluatorCfg
    from source.model import get_model
    from source.model.model_autoencoder import Encoder, ModelAutoencoderCfg, patchify, unpatchify
    from source.evaluation.benchmarker import Benchmarker  # after source.model: circular import otherwise

from eval_loopcraft import resolve_keys  # noqa: E402

import src.configuration.resolvers  # noqa: E402, F401 -- registers the OmegaConf resolvers
from src.data.dataset_minecraft import build_minecraft_dataloaders  # noqa: E402
from src.metrics import MetricSuite  # noqa: E402
from src.metrics.bands import BandFrechet  # noqa: E402
from src.tasks.episode_select import load_keys, load_scene_map, scene_key  # noqa: E402


def load_encoder(model_cfg, path: Path) -> Encoder:
    """Load the encoder half of the MilliVid autoencoder checkpoint."""
    enc_cfg = ModelAutoencoderCfg(
        model_cfg.available_num_levels,
        model_cfg.image_shape,
        model_cfg.patch_shape,
        model_cfg.latent_channels,
        "autoencoder",
        0.0,
        Path(),
        Path(),
        "adaptive",
    )
    encoder = Encoder(enc_cfg)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model"]
    encoder.load_state_dict({k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")})
    return encoder.to("cuda").eval()


@torch.no_grad()
def write_pyramid(
    encoder: Encoder, image01: torch.Tensor, action_ids: torch.Tensor, path: Path, chunk: int
) -> None:
    """Encode ``(T, 3, H, W)`` 0-1 frames into all levels and save them, as the autoencoder ``test_step``."""
    latents = defaultdict(list)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for frames in image01.split(chunk, dim=0):
            patches, indices = patchify(frames, encoder.cfg)
            tokens = encoder(patches, indices)
            for level, x in enumerate(unpatchify(tokens[..., None, None], encoder.cfg)):
                latents[level].append(x)
    levels = tuple(torch.cat(latents[lv], dim=0).cpu() for lv in range(len(latents)))
    actions = torch.zeros(image01.shape[0], ActionEncoder.num_action_channels(), dtype=torch.float32)
    actions[:, 0] = action_ids  # only column 0 reaches ActionEncoder
    save_pyramid(path, levels, actions)


class _FrameSink(Benchmarker):
    """Stand in for upstream's Benchmarker: keep the decoded generated frames as uint8, score nothing.

    A subclass only because upstream's ``benchmarker`` property is type-checked; ``Benchmarker.__init__``
    (image dataset + seven metric backbones) is deliberately skipped.

    Args:
        workspace: Folder upstream writes its per-episode latents to.
        first: First generated frame.
        end: One past the last generated frame.
    """

    def __init__(self, workspace: Path, first: int, end: int):
        nn.Module.__init__(self)
        self.workspace, self.first, self.end = workspace, first, end
        self.frames: dict[str, np.ndarray] = {}

    def get_output_path(self, metadata) -> Path:  # ModelVideoUniversal saves <key>_latents.npz here
        return self.workspace

    def benchmark(self, video, keys, results, metadata, chunk_size: int = 16) -> None:
        out, expect = None, self.first
        for frame, index in video:
            assert index == expect, f"decoded frame {index}, expected {expect}"
            if out is None:
                out = np.empty((frame.shape[0], self.end - self.first, *frame.shape[1:]), dtype=np.uint8)
            # MillividVAEDecoder then decode_uint8, op for op.
            x = frame.float().clamp(0, 1).mul(2).sub(1)
            v = x.add(1).mul(0.5).clamp(0, 1)
            out[:, index - self.first] = v.mul(255).clamp(0, 255).to(torch.uint8).numpy()
            expect += 1
        assert expect == self.end, f"decoded frames stop at {expect}, expected {self.end}"
        self.frames = dict(zip(keys, out))


def compose_upstream(cfg, spec, latents_dir: Path) -> EvaluatorCfg:
    """Compose upstream's ``evaluate`` config for one method."""
    overrides = [
        f"+experiment=[{spec.experiment},eval_test_set]",
        f"checkpoint_step={int(cfg.checkpoint_step)}",
        "split=all",
        f"batch_size={int(cfg.batch_size)}",
        f"model.decoder_path=[{Path(cfg.ckpt_dir) / cfg.decoder}]",
        f"model.image_dataset.path=[{latents_dir}]",  # never read: the Benchmarker is replaced
        f"model.test_num_frames={int(cfg.test_num_frames)}",
        f"model.first_denoised_frame={int(cfg.first_denoised_frame)}",
        f"model.sampling_steps={int(cfg.sampling_steps)}",
        f"dataset.path=[{latents_dir}]",
    ]
    GlobalHydra.instance().clear()
    with initialize_config_dir(str(Path(cfg.millivid_root) / "config"), version_base=None):
        mcfg = compose(config_name="evaluate", overrides=overrides)
    GlobalHydra.instance().clear()
    return get_typed_config(mcfg, EvaluatorCfg)


def build_evaluator(cfg, name: str, latents_dir: Path, workspace: Path) -> Evaluator:
    """Build upstream's Evaluator with its model loaded as ``Evaluator.load_model`` does."""
    spec = cfg.methods[name]
    ev = Evaluator(compose_upstream(cfg, spec, latents_dir), workspace)
    model = get_model(ev.cfg.model).to("cuda").eval()
    model.load_state_dict(torch.load(Path(cfg.ckpt_dir) / spec.checkpoint, map_location="cpu")["model"])
    ev._model = model
    return ev


def done_episodes(shard_dir: Path) -> set[int]:
    """Return the episodes already saved in the shard's segments."""
    return {
        e for p in sorted(shard_dir.glob("seg*.pt")) for e in torch.load(p, map_location="cpu")["episodes"]
    }


def main() -> None:
    """Generate one shard's episodes with every configured baseline and save their scored segments."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        cfg = compose(config_name="eval/minecraft_baselines", overrides=sys.argv[1:])
    OmegaConf.resolve(cfg)
    GlobalHydra.instance().clear()
    device = "cuda"
    torch.manual_seed(int(cfg.seed))

    first, total = int(cfg.first_denoised_frame), int(cfg.test_num_frames)
    n, k, sid, bs = int(cfg.num_eval_scenes), int(cfg.num_shards), int(cfg.shard_id), int(cfg.batch_size)
    per = -(-n // k)  # the contiguous shard blocks of eval_minecraft_generation
    lo_ep, hi_ep = sid * per, min(n, (sid + 1) * per)
    methods = list(cfg.methods)
    # Episode selection: by official key when an index.json is given, else by stream position. `offset`
    # keeps the episode numbering of two passes over different roots disjoint, since each root numbers
    # its own scenes from zero.
    wanted = load_keys(cfg.get("episode_keys"))
    scene_map = load_scene_map(cfg.get("episode_map"))
    offset, sel = int(cfg.get("episode_offset", 0)), 0
    save_videos, fps = bool(cfg.get("save_videos", False)), int(cfg.get("fps", 8))

    shard_dir = Path(cfg.out_dir) / f"shard{sid}of{k}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done = done_episodes(shard_dir)
    seg_path = shard_dir / f"seg{len(list(shard_dir.glob('seg*.pt')))}.pt"
    tmp = Path(cfg.tmp_root) / f"shard{sid}of{k}"
    latents_dir, workspace = tmp / "latents", tmp / "workspace"
    shutil.rmtree(tmp, ignore_errors=True)
    workspace.mkdir(parents=True)
    print(
        f"[baselines-suite] shard {sid}/{k} episodes [{lo_ep}, {hi_ep}) +{offset} | {len(done)} already "
        f"done | selection {'index.json (' + str(len(wanted)) + ' keys)' if wanted else 'stream order'}"
        f"{' + scene map' if scene_map else ''} | methods {methods} | generate [{first}, {total}) at "
        f"{cfg.sampling_steps} steps, batch {bs} -> {seg_path}"
    )

    # Reference metrics from the suite; FID / FVD only per band, as eval_minecraft_generation reports them.
    metrics_cfg = OmegaConf.to_container(cfg.metrics, resolve=True)
    metrics_cfg["distribution"] = {**metrics_cfg["distribution"], "enable": False}
    metrics_cfg["latent"] = {"enable": False}
    suite = MetricSuite(OmegaConf.create(metrics_cfg), device, curves=tuple(methods))
    band = BandFrechet(cfg.metrics.distribution, device, tuple(methods))

    encoder = None
    evaluators: dict[str, Evaluator] = {}
    sink = _FrameSink(workspace, first, total)
    seg = {
        "shard": {"id": sid, "num_shards": k, "block": [lo_ep, hi_ep]},
        "config": OmegaConf.to_container(cfg, resolve=True),
        "episodes": [],
        "scenes": [],
        "reference": {m: {} for m in methods},
        "seconds": {m: [] for m in methods},
    }

    _, _, ds = build_minecraft_dataloaders(
        cfg.data, seed=int(cfg.seed), train_batch_size=1, num_eval=n, split="eval_stream"
    )
    stream = iter(ds)
    batch_eps, keys, gts, scenes = [], [], {}, []
    for sample in stream:
        key = scene_key(str(sample["scene"]), scene_map)
        if wanted is not None and key not in wanted:
            continue
        e, sel = sel, sel + 1
        if e < lo_ep:
            continue
        if e >= hi_ep:
            break
        # Batches are fixed by position, so a resume re-forms them identically: batch composition is
        # part of the sampled noise. A batch is therefore skipped only when all of its episodes are done.
        b_lo = lo_ep + ((e - lo_ep) // bs) * bs
        if all(x + offset in done for x in range(b_lo, min(hi_ep, b_lo + bs))):
            continue
        if not batch_eps:
            shutil.rmtree(latents_dir, ignore_errors=True)
            latents_dir.mkdir(parents=True)
        # Each episode is reduced to its GT uint8 and a pyramid on disk right away, so a batch of decoded
        # fp32 episodes never sits in RAM.
        img = sample["image"]
        assert img.shape[0] == total, f"episode {e} has {img.shape[0]} frames, expected {total}"
        gts[key] = (img.to(device, torch.bfloat16)[first:].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        if encoder is None:
            enc_cfg = compose_upstream(cfg, cfg.methods[methods[0]], latents_dir).model
            encoder = load_encoder(enc_cfg, Path(cfg.ckpt_dir) / cfg.decoder)
        ids = sample["action"].argmax(dim=-1).float()
        write_pyramid(encoder, img.to(device), ids, latents_dir / f"{key}.pyramid", int(cfg.encode_chunk))
        batch_eps.append(e + offset)
        keys.append(key)
        scenes.append(str(sample["scene"]))
        del sample, img
        if len(batch_eps) < bs and e + 1 < hi_ep:
            continue
        (latents_dir / "index.json").write_text(json.dumps({key: total for key in keys}))

        for m in methods:
            if m not in evaluators:
                evaluators[m] = build_evaluator(cfg, m, latents_dir, workspace)
            ev = evaluators[m]
            ev.dataset = get_dataset(ev.cfg.dataset, ev.cfg.split)
            indices = resolve_keys(ev.dataset, keys)
            ev._model._benchmarker = sink
            t0 = time.time()
            ev.evaluate_example(tuple(f"index_{i}" for i in indices), tuple(BytesIO() for _ in indices))
            gen_s = time.time() - t0

            for key, scene in zip(keys, scenes):
                pred = sink.frames.pop(key)

                for name, arr in suite.update_video(m, pred, gts[key]).items():
                    seg["reference"][m].setdefault(name, []).append(np.asarray(arr))

                band.update(m, pred, gts[key])
                if save_videos:
                    # Local import: the task does not otherwise need the video stack.
                    from src.tasks.reversal_common import save_mp4

                    vdir = Path(cfg.out_dir) / "videos"
                    vdir.mkdir(parents=True, exist_ok=True)
                    save_mp4(pred, vdir / f"{scene}_{m}.mp4", fps)
                    gt_path = vdir / f"{scene}_gt.mp4"  # the same GT for every method; write it once
                    if not gt_path.is_file():
                        save_mp4(gts[key], gt_path, fps)
            seg["seconds"][m].append({"generate": gen_s, "total": time.time() - t0, "episodes": len(keys)})
            shutil.rmtree(workspace, ignore_errors=True)
            workspace.mkdir(parents=True)
            psnr = np.mean([seg["reference"][m]["psnr"][-i].mean() for i in range(1, len(keys) + 1)])
            print(
                f"[baselines-suite] {m} episodes {batch_eps}: generate {gen_s:.0f} s, total "
                f"{time.time() - t0:.0f} s, psnr {psnr:.2f}"
            )

        seg["episodes"] += batch_eps
        seg["scenes"] += scenes
        seg["frechet"] = band.state()
        part = seg_path.with_suffix(".tmp")
        torch.save(seg, part)
        os.replace(part, seg_path)
        print(f"[baselines-suite] saved {len(seg['episodes'])} episodes -> {seg_path}")
        batch_eps, keys, gts, scenes = [], [], {}, []

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[baselines-suite] shard {sid}/{k} done")


if __name__ == "__main__":
    main()
