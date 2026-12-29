"""SMART on Memory Maze as the table's PFLOPs cells count it: the model loader and the two counted paths.

The scored rollout masks the DiT's whole clean cache to its window and rebuilds the memory from ``[0, s)`` at every
chunk. The table counts the same computation without the redundant work:

  * ``generate_chunk_cached_windowed``: the cache sliced to the keys the mask allows (the sink and cached frames
    ``[s - W, s)``), so the masked-out query-key products are never computed. The cache build
    (``extend_clean_cache``) is left as it is, the convention of the Causal (100F) row's rolling cache.
  * ``CountedRoller``: the memory carried across chunks (``CoarseRoller``), every frame written once.
"""

from __future__ import annotations

import types
from pathlib import Path

import torch
from omegaconf import OmegaConf

from src.data.camera_geometry import MEMORY_MAZE_CAMERA_PITCH_DEG as PITCH_DEG
from src.model.chunkwise_attn.geometry import _assemble_token_index, build_token_cams
from src.model.chunkwise_attn.kv_cache import cached_block
from src.model.dit import build_dit
from src.model.memory.slot.coarse import CoarseRoller
from src.model.vae.vae_utils import vae_from_cfg
from src.utils.checkpoint import load_checkpoint


@torch.no_grad()
def generate_chunk_cached_windowed(
    self, cache, coarse_chunk, noisy_chunk, c2w, K, t_chunk, s, conf_chunk=None
) -> torch.Tensor:
    """Run ``MemoryDiT.generate_chunk_cached`` with the cache sliced to the sink + ``[s - W, s)``, not masked."""
    B, device = noisy_chunk.shape[0], noisy_chunk.device
    T, N, W, ppf = c2w.shape[1], self.chunk_n, self.window_w, self.ppf
    n_read = noisy_chunk.shape[1]
    assert cache.n_frames == min(s, T - N), f"cache holds {cache.n_frames} frames, chunk s={s}"

    idx = _assemble_token_index(
        [], [], list(range(s, s + n_read)), N, ppf, self.grid_w, device, use_coarse=False
    )
    x = self._patch_embed(self._with_cond(noisy_chunk, coarse_chunk, self._trust_from_conf(conf_chunk)))
    P, P_inv = build_token_cams(c2w.float(), K.float(), idx, ppf, self.trans_scale)
    cam = (P.to(x.dtype), P_inv.to(x.dtype))
    sink_kv = self._sink_kv(cache.sink_lat, c2w, K, s - W - 1) if self.sink_t_mode == "near" else None

    # Exactly the keys generate_chunk_cached's mask allows: frame 0 (sink) and cached frames [s - W, s).
    lo = max(1, s - W)
    keep = torch.cat(
        [
            torch.arange(ppf, device=device),
            torch.arange(lo * ppf, max(lo, cache.n_frames) * ppf, device=device),
        ]
    )

    t_tok = t_chunk[:, None].expand(B, x.shape[1]).to(torch.float32)
    e_time, e_mod = self.embed_timesteps(t_tok)
    t_idx = idx.t_idx[None].expand(B, -1)
    for i, block in enumerate(self.blocks):
        k = cache.k[i] if sink_kv is None else torch.cat([sink_kv[i][0], cache.k[i][:, :, ppf:]], 2)
        v = cache.v[i] if sink_kv is None else torch.cat([sink_kv[i][1], cache.v[i][:, :, ppf:]], 2)
        x, _, _ = cached_block(
            block, x, e_mod, cam, self.freqs, t_idx, idx.h_pos, idx.w_pos,
            k_prev=k[:, :, keep], v_prev=v[:, :, keep], mask=None,
        )  # fmt: skip

    return self._unpatchify(self._head_forward(x, e_time), n_q=n_read)


def set_path(model, windowed: bool) -> None:
    """Route the rollout's generation calls through the sliced (True) or the model's own masked (False) path."""
    if windowed:
        model.generate_chunk_cached = types.MethodType(generate_chunk_cached_windowed, model)
    else:
        model.__dict__.pop("generate_chunk_cached", None)


class CountedRoller:
    """Read chunks from a carried store, as a drop-in for ``ssm_coarse_chunk``, and count the frames read.

    The addresses are hoisted on the first call. Every call then writes the memory frames the store does not hold
    yet, each exactly once, and reads the chunk's poses.

    Attributes:
        roller: The ``CoarseRoller`` (None before the first call); ``roller.s`` is the number of written frames.
        read_frames: Frames read so far.
    """

    def __init__(self):
        self.roller = None
        self.read_frames = 0

    def __call__(self, ssm, mem, c2w, K, reads, return_conf: bool = False):
        if self.roller is None:
            self.roller = CoarseRoller(ssm)
            self.roller.hoist(c2w, K)
        self.roller.advance(mem[:, self.roller.s :], c2w, K)
        self.read_frames += int(reads.numel())
        return self.roller.read(int(reads.numel()), c2w, K, return_conf=return_conf)


def load(ckpt: Path, memory_ckpt: Path, vae: Path, device: str, dtype: torch.dtype) -> tuple:
    """Build the DiT with ``memory_ckpt`` swapped in, as ``src.tasks.eval_maze_generation`` does for ``memory_ckpt=``.

    Args:
        ckpt: The DiT checkpoint: a slim release file or ``<run>/checkpoints/<name>.pt`` of a training run.
        memory_ckpt: The memory checkpoint, either form; its run config names the camera rig.
        vae: The VAE checkpoint, replacing the run config's own path.
        device: Device of the model.
        dtype: Dtype of the model.

    Returns:
        ``(model, cam, wan_shift, seed, vae_enc, vae_dec)``; ``cam`` holds the dataset's camera kwargs.
    """
    sd, run_cfg, _ = load_checkpoint(ckpt)
    OmegaConf.resolve(run_cfg)
    run_cfg.model.memory_ckpt = str(memory_ckpt)
    run_cfg.evaluate.vae_path = str(vae)
    seed = int(run_cfg.seed)
    torch.manual_seed(seed)

    model = build_dit(run_cfg).to(device, dtype)
    # The DiT checkpoint carries the ssm.* weights it trained against: drop them and load the swapped memory.
    missing, unexpected = model.load_state_dict(
        {k: v for k, v in sd.items() if not k.startswith("ssm.")}, strict=False
    )
    assert not [k for k in missing if not k.startswith("ssm.")] and not unexpected, (
        missing[:5],
        unexpected[:5],
    )
    ssm_sd, ssm_cfg, _ = load_checkpoint(memory_ckpt)
    model.ssm.load_state_dict({k.removeprefix("ssm."): v for k, v in ssm_sd.items()}, strict=True)
    model.eval()
    model.sink_t_mode = "absolute"
    assert model.clean_stream != "self", "the sliced path replaces the cached rollout only"
    vae_enc, vae_dec = vae_from_cfg(run_cfg.evaluate)

    ssm_data = ssm_cfg.data
    cam = {
        "eye_height": float(run_cfg.data.get("eye_height", ssm_data.get("eye_height", 0.45))),
        "fov_vertical_deg": float(
            run_cfg.data.get("fov_vertical_deg", ssm_data.get("fov_vertical_deg", 80.0))
        ),
        "height": int(ssm_data.get("height", 64)),
        "width": int(ssm_data.get("width", 64)),
        "pitch_deg": float(ssm_data.get("camera_pitch_deg", PITCH_DEG)),
    }
    wan_shift = float(run_cfg.train.t_sampling.get("wan_shift", 1.0))
    print(f"[maze-rows] {ckpt} + {memory_ckpt} | W={model.window_w} N={model.chunk_n} | {cam}")
    return model, cam, wan_shift, seed, vae_enc, vae_dec
