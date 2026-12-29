"""Convert a pretrained bidirectional ``DiTBidir`` checkpoint into a Lyra 2.0 ``Lyra2WanModel`` init file.

Both models share the Wan2.1 backbone and the same 3D RoPE layout, so the transfer:

  * renames the attention keys (``attn.{q,k,v,o}_proj`` -> ``self_attn.{q,k,v,o}``,
    ``attn.{q,k}_norm`` -> ``self_attn.norm_{q,k}``);
  * reshapes the patch embed from ``Conv3d (dim, 36, 1, 1, 1)`` to Lyra's ``Linear (dim, 36)``;
  * initializes ``cam_encoder`` / ``buffer_encoder`` so the conditioning output is zero at step 0.

Lyra tiles ``clean_patch_embeddings`` from ``patch_embedding`` itself, so they are not written.
Settings live in ``configs/utils/export_dit_to_lyra.yaml``; its ``net.*`` block must agree with
``configs/model/dit/memory_dit.yaml`` and is asserted against the checkpoint.

Run::

    python -m src.utils.export_dit_to_lyra dit=checkpoints/maze/dit_pretrain.pt out=outputs/baselines/geocache/converted.pth

Then launch the Lyra finetune with a fresh output folder.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

# DiTBidir attention submodule/parameter names -> Lyra's. Everything else already matches.
_RENAMES = {
    ".attn.q_proj.": ".self_attn.q.",
    ".attn.k_proj.": ".self_attn.k.",
    ".attn.v_proj.": ".self_attn.v.",
    ".attn.o_proj.": ".self_attn.o.",
    ".attn.q_norm.": ".self_attn.norm_q.",
    ".attn.k_norm.": ".self_attn.norm_k.",
}

# Structural maze net kwargs: flags Lyra2Model.build_net force-sets (lyra2_model.py), so they must
# be replicated here or the reference model would miss cam_/buffer_encoder. The size block
# (num_layers / dim / ffn_dim / num_heads / in_dim / out_dim) comes from
# configs/utils/export_dit_to_lyra.yaml, because it has to track the DiT backbone.
LYRA_MAZE_NET_KWARGS = {
    "model_type": "i2v",
    "patch_size": (1, 1, 1),
    "text_len": 512,
    "freq_dim": 256,
    "text_dim": 4096,
    "window_size": (-1, -1),
    "qk_norm": True,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "concat_padding_mask": False,
    "cp_comm_type": "p2p",
    "conv_patchify": False,
    "disable_cross_attn": True,
    "use_plucker_condition": True,
    # 256 per 's' slot of framepack_type (3 slots); overridden by the config's net block.
    "buffer_in_dim": 768,
    "buffer_pixelshuffle": True,
    "buffer_sincos_multires": 2,
    "use_correspondence": True,
    "inject_kq_only": True,
    "buffer_mlp_squeeze_dim": 256,
}


def _load_state_dict(path: Path) -> dict:
    """Load a checkpoint and unwrap the optional ``{"model": ...}`` envelope."""
    sd = torch.load(path, map_location="cpu")
    return sd.get("model", sd) if isinstance(sd, dict) else sd


def _expected_source_keys(n_blocks: int) -> set[str]:
    """Return the exact key set a ``DiTBidir`` checkpoint must have."""
    keys = {
        "patch_embedding.weight",
        "patch_embedding.bias",
        "time_embedding.0.weight",
        "time_embedding.0.bias",
        "time_embedding.2.weight",
        "time_embedding.2.bias",
        "time_projection.1.weight",
        "time_projection.1.bias",
        "head.modulation",
        "head.head.weight",
        "head.head.bias",
    }
    for i in range(n_blocks):
        keys.add(f"blocks.{i}.modulation")
        for p in ("q", "k", "v", "o"):
            keys |= {f"blocks.{i}.attn.{p}_proj.weight", f"blocks.{i}.attn.{p}_proj.bias"}
        keys |= {f"blocks.{i}.attn.q_norm.weight", f"blocks.{i}.attn.k_norm.weight"}
        for j in (0, 2):
            keys |= {f"blocks.{i}.ffn.{j}.weight", f"blocks.{i}.ffn.{j}.bias"}

    return keys


def _net_kwargs(net: DictConfig | dict) -> dict:
    """Merge the structural maze flags with the config's size block (minus ``num_layers``).

    ``num_layers`` is an explicit ``Lyra2WanModel`` argument, not a net kwarg, so it is dropped here
    and passed separately by :func:`_reference_state_dict`.
    """
    size = {k: v for k, v in dict(net).items() if k != "num_layers"}
    return {**LYRA_MAZE_NET_KWARGS, **size}


def _zero_conditioning(n_blocks: int, dim: int, ref: torch.Tensor, net_kwargs: dict) -> dict:
    """Initialize Lyra's camera / correspondence encoders so conditioning starts at zero but can train.

    ``cam_encoder`` is zero; ``buffer_encoder`` gets Lyra's trunc-normal init on layer 0 and zero on
    layer 1, so both branches output zero yet receive gradient (as in ControlNet). Shapes follow
    ``wan2pt1_lyra2.py``.

    Args:
        n_blocks: Number of transformer blocks.
        dim: Model width.
        ref: Tensor whose dtype and device the new weights take.
        net_kwargs: Resolved Lyra net kwargs (:func:`_net_kwargs`).

    Returns:
        The encoder weights of every block, keyed by Lyra parameter name.
    """
    k = net_kwargs
    pt, ph, pw = k["patch_size"]
    cam_dim = 384 * ph * pw
    buffer_dim = k["buffer_in_dim"] * pt * ph * pw
    buffer_embed_dim = buffer_dim * 2 * k["buffer_sincos_multires"]
    squeeze = k["buffer_mlp_squeeze_dim"]

    # Deterministic layer-0 init so re-exports are reproducible.
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(0)
    std = 1.0 / (dim**0.5)  # matches Lyra2AttentionBlock.init_weights (wan2pt1_lyra2.py)
    out = {}
    for i in range(n_blocks):
        out[f"blocks.{i}.cam_encoder.weight"] = ref.new_zeros(dim, cam_dim)
        w0 = ref.new_empty(squeeze, buffer_embed_dim)
        torch.nn.init.trunc_normal_(w0, std=std, a=-3 * std, b=3 * std)
        out[f"blocks.{i}.buffer_encoder.0.weight"] = w0
        out[f"blocks.{i}.buffer_encoder.1.weight"] = ref.new_zeros(dim, squeeze)

    torch.random.set_rng_state(gen_state)

    return out


def convert(sd: dict, net_kwargs: dict, zero_conditioning: bool = True) -> dict:
    """Map a ``DiTBidir`` state dict onto ``Lyra2WanModel`` key names and shapes.

    Args:
        sd: The ``DiTBidir`` state dict (unwrapped), as written by ``train_dit_pretrain``.
        net_kwargs: Resolved Lyra net kwargs (:func:`_net_kwargs`); ``in_dim`` is checked against
            the checkpoint's patch embed, the rest is used for the conditioning shapes.
        zero_conditioning: Emit ``cam_encoder`` / ``buffer_encoder`` weights whose output is zero
            at step 0, rather than leaving Lyra's random init in place. See
            :func:`_zero_conditioning` for why only the buffer stack's last layer is zeroed.

    Returns:
        A new state dict with Lyra key names, unprefixed (no ``net.``), on CPU in fp32.
    """
    lyra_in_dim = int(net_kwargs["in_dim"])
    n_blocks = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    # A MemoryDiT checkpoint carries the same non-`ssm.` keys, so it would convert here without
    # complaint, but it is trained chunk-causally with camera PRoPE, so its RoPE channel layout
    # differs from Lyra's and the transfer would be silently wrong.
    ssm_keys = sorted(k for k in sd if k.startswith("ssm."))
    assert not ssm_keys, (
        f"this looks like a MemoryDiT checkpoint ({len(ssm_keys)} 'ssm.*' keys), not a "
        "pretrained DiTBidir one. MemoryDiT was trained with camera PRoPE (d_cam=20); its attention "
        "weights expect a different RoPE channel layout than Lyra's d_cam=0."
    )
    expected = _expected_source_keys(n_blocks)
    assert set(sd) == expected, (
        f"unexpected source key set: missing {sorted(expected - set(sd))[:5]}, "
        f"extra {sorted(set(sd) - expected)[:5]}"
    )
    w = sd["patch_embedding.weight"]  # (dim, in_ch, pt, ph, pw)
    dim, in_ch = w.shape[0], w.shape[1]
    assert tuple(w.shape[2:]) == (1, 1, 1), (
        f"patch_size must be (1,1,1) to transfer: our _unpatchify packs (c pt ph pw) while Lyra "
        f"packs (pt ph pw c) (wan2pt1_lyra2.py:1034); they only coincide at (1,1,1). Got {tuple(w.shape[2:])}"
    )
    # DiTBidir carries the Wan2.1-I2V channel conditioning, so this is a pure reshape and Lyra's
    # 20 conditioning columns arrive pretrained.
    assert in_ch == lyra_in_dim, (
        f"patch embed has {in_ch} in-channels but Lyra's in_dim is {lyra_in_dim}. The pretrained DiT must use "
        f"the same [latent(16) | mask(4) | cond(16)] layout; a 16-channel checkpoint predates the "
        "channel-conditioning change and would silently lose Lyra's conditioning path."
    )

    # Conv3d -> Linear: flatten(1) has row order (c, pt, ph, pw), matching Lyra's
    # rearrange(..., "-> b f hh ww (c pt ph pw)") in wan2pt1_lyra2.py.
    new_w = w.flatten(1)  # (dim, 36)

    # The bias passes through untouched. DiTBidir has no stream-type tag to fold in, which is
    # what lets Lyra's `copy_weights_to_clean_patch_embeddings` (wan2pt1_lyra2.py, enabled by
    # init_framepack_weights=True) tile this bias into the history embeddings without stamping
    # them with a generation-stream tag.
    out = {"patch_embedding.weight": new_w, "patch_embedding.bias": sd["patch_embedding.bias"]}
    for k, v in sd.items():
        if k.startswith("patch_embedding."):
            continue

        new_k = k
        for src, dst in _RENAMES.items():
            if src in k:
                new_k = k.replace(src, dst)
                break

        out[new_k] = v

    if zero_conditioning:
        out.update(_zero_conditioning(n_blocks, dim, new_w, net_kwargs))

    # Lyra's torch.load runs with no map_location (easy_io torch_handler) and the plain-tensor
    # branch of its dcp.py does no .to(), so a CUDA-saved checkpoint would restore onto the saved
    # device index on every rank. Save CPU fp32.
    return {k: v.detach().cpu().float() for k, v in out.items()}


def _reference_state_dict(num_layers: int, net_kwargs: dict) -> dict:
    """Build a real ``Lyra2WanModel`` on ``meta`` and return its state dict (shapes only).

    Lyra's ``non_strict_load_model`` (``imaginaire/utils/checkpointer.py``) drops shape-mismatched
    keys and only logs them, so the conversion is verified against the actual class here.

    Raises:
        RuntimeError: If ``Lyra2WanModel`` cannot be imported.
    """
    try:
        from lyra_2._src.modules.selective_activation_checkpoint import SACConfig
        from lyra_2._src.networks.wan2pt1_lyra2 import Lyra2WanModel
    except (ImportError, RuntimeError) as e:  # transformer_engine / flash-attn need the CUDA stack
        raise RuntimeError(
            f"cannot import Lyra2WanModel to verify the conversion ({e}). Run this on a GPU node "
            "with the CUDA toolkit and cuDNN that Lyra's transformer_engine / flash-attn builds need. "
            "Setting skip_verify=true writes the file unchecked -- Lyra's loader fails silently on "
            "a bad state dict, so only do that if you have verified some other way."
        ) from e

    with torch.device("meta"):
        net = Lyra2WanModel(
            num_layers=num_layers,
            sac_config=SACConfig(mode="none"),
            postpone_checkpoint=False,
            **net_kwargs,
        )

    return net.state_dict()


def _assert_net_matches_ckpt(sd: dict, net: DictConfig) -> None:
    """Cross-check the config's size block against what the checkpoint holds.

    Everything except ``num_heads`` is recoverable from the tensors, so a stale config is caught
    here, with a message naming the fix, instead of surfacing as shape mismatches from the Lyra
    reference model.
    """
    w = sd["patch_embedding.weight"]
    found = {
        "num_layers": len({k.split(".")[1] for k in sd if k.startswith("blocks.")}),
        "dim": w.shape[0],
        "in_dim": w.shape[1],
        "ffn_dim": sd["blocks.0.ffn.0.weight"].shape[0],
    }
    bad = {k: (int(v), int(net[k])) for k, v in found.items() if int(net[k]) != int(v)}
    assert not bad, (
        f"configs/utils/export_dit_to_lyra.yaml net.* disagrees with {' '.join(f'{k}: ckpt={c} cfg={g}' for k, (c, g) in bad.items())}. "
        "Keep net.* in lockstep with configs/model/dit/memory_dit.yaml and with Lyra's "
        "experiment_maze_from_bidir.py."
    )


@hydra.main(version_base=None, config_path="../../configs/utils", config_name="export_dit_to_lyra")
def main(cfg: DictConfig) -> None:
    """Convert ``cfg.dit`` to a Lyra-loadable ``.pth`` at ``cfg.out`` (see the module docstring)."""
    OmegaConf.resolve(cfg)
    dit_path, out_path = Path(str(cfg.dit)), Path(str(cfg.out))

    # Lyra's dcp.py dispatches on this exact suffix; a ".pt" is treated as a DCP directory and the
    # run fails later in _check_checkpoint_exists.
    assert out_path.suffix == ".pth", f"Lyra only recognises a '.pth' single-file checkpoint; got {out_path}"
    assert dit_path.is_file(), f"dit checkpoint not found: {dit_path}"

    sd = _load_state_dict(dit_path)
    _assert_net_matches_ckpt(sd, cfg.net)
    num_layers = int(cfg.net.num_layers)
    net_kwargs = _net_kwargs(cfg.net)
    zero_cond = bool(cfg.zero_conditioning)

    converted = convert(sd, net_kwargs, zero_conditioning=zero_cond)
    print(f"dit  {dit_path}\t{len(sd)} keys\t{num_layers} blocks")
    print(f"converted\t{len(converted)} keys (zero_conditioning={zero_cond})")

    if not cfg.skip_verify:
        ref = _reference_state_dict(num_layers, net_kwargs)
        unexpected = sorted(set(converted) - set(ref))
        mismatched = sorted(
            f"{k}: ours {tuple(converted[k].shape)} vs lyra {tuple(ref[k].shape)}"
            for k in set(converted) & set(ref)
            if converted[k].shape != ref[k].shape
        )
        # Lyra params not supplied; they stay at Lyra's fresh init.
        residual = sorted(set(ref) - set(converted))

        # The params that may be left unsupplied. cam_/buffer_encoder appear here only under
        # zero_conditioning=false; clean_patch_embeddings are tiled from patch_embedding at
        # iteration 0 by init_framepack_weights=True.
        allowed = ("cam_encoder", "buffer_encoder", "clean_patch_embeddings", "accum_", "_extra_state")
        print(f"unexpected\t{len(unexpected)}\t{unexpected[:6]}{' ...' if len(unexpected) > 6 else ''}")
        print(f"shape mismatch\t{len(mismatched)}\t{mismatched[:6]}")
        print(f"left at lyra init\t{len(residual)}")
        for pat in allowed:
            n_ = sum(1 for k in residual if pat in k)
            if n_:
                print(f"  {pat}\t{n_}")

        unaccounted = [k for k in residual if not any(p in k for p in allowed)]
        assert not unexpected and not mismatched, (
            "converted state dict does not fit Lyra2WanModel -- refusing to write. An unexpected "
            "key means the rename table is wrong; a shape mismatch means in_dim/num_layers/dim "
            "disagree with the maze net config."
        )
        assert not unaccounted, f"unexpected Lyra params left uninitialized: {unaccounted}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, out_path)
    print(
        f"wrote\t{out_path}\t({len(converted)} keys)\n"
        f"launch with: checkpoint.load_path={out_path.resolve()} "
        f"model.config.net.num_layers={num_layers} checkpoint.load_training_state=False"
    )


if __name__ == "__main__":
    main()
