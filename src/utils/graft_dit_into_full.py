"""Merge pretrained bidirectional DiT weights and a memory checkpoint into one ``MemoryDiT`` init checkpoint.

Bidirectional pretraining (``train_dit_pretrain.py``) trains ``DiTBidir``, whose parameter names and
shapes are identical to ``MemoryDiT``'s non-``ssm.`` parameters; the memory-conditioned finetune
(``train_dit_maze.py``, ``configs/maze/dit.yaml``) needs a full ``MemoryDiT`` state dict.

The trainer warm-starts from the result unchanged: ``maybe_resume`` loads the weights ``strict=True``
and, finding no ``<name>.train_state.pt`` sidecar, starts a fresh optimizer at step 1. This script
therefore writes the merged weights and no sidecar, and the launcher passes the file as
``checkpoint_paths.resume`` (see ``scripts/maze/train_dit.sh``).

Run::

    python -m src.utils.graft_dit_into_full --dit checkpoints/maze/dit_pretrain.pt --ssm checkpoints/maze/memory.pt --out outputs/maze/dit/init.pt
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import src.configuration.resolvers as resolvers  # noqa: F401 -- registers OmegaConf resolvers


def _load_state_dict(path: Path) -> dict:
    """Load a checkpoint and unwrap the optional ``{"model": ...}`` envelope."""
    sd = torch.load(path, map_location="cpu")
    return sd.get("model", sd) if isinstance(sd, dict) else sd


def _prefix_counts(keys) -> dict[str, int]:
    """Count keys by their first name segment, for the summary print."""
    return dict(sorted(Counter(k.split(".", 1)[0] for k in keys).items()))


if __name__ == "__main__":
    """Merge, verify against a real ``MemoryDiT``, then write the init checkpoint."""
    REPO_ROOT = Path(__file__).resolve().parents[2]

    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument(
        "--dit", type=Path, required=True, help="Bidirectional pretraining checkpoint (prefer latest.ema.pt)"
    )
    ap.add_argument("--ssm", type=Path, required=True, help="Frozen SlotMemory checkpoint of the memory run")
    ap.add_argument("--out", type=Path, required=True, help="Destination init.pt (no sidecar is written)")
    ap.add_argument(
        "--config-name",
        default="maze/dit",
        help="Memory-conditioned DiT config used to build the model (default: the paper maze DiT, arch memory_dit)",
    )
    args = ap.parse_args()

    dit_sd = _load_state_dict(args.dit)
    ssm_sd = _load_state_dict(args.ssm)
    merged = {**dit_sd, **{f"ssm.{k}": v for k, v in ssm_sd.items()}}

    # Verify against a MemoryDiT built from its config, with model.memory_ckpt pointing at the same
    # memory (its arch is read from that checkpoint's own run config, so a mismatched --ssm surfaces
    # here as a key/shape diff rather than as a strict-load failure inside the training job).
    with initialize_config_dir(version_base=None, config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(config_name=args.config_name, overrides=[f"model.memory_ckpt={args.ssm}"])

    OmegaConf.resolve(cfg)

    # MemoryDiT takes the memory's draft through the Wan-I2V conditioning channels, so its patch
    # embed is 36-ch like the pretrained DiT's and the graft is a pure copy.
    arch = cfg.model.get("arch", "raven")
    assert arch == "memory_dit", f"graft target must be model.arch=memory_dit, got {arch!r}"
    from src.model.dit.dit_memory import MemoryDiT as _StageB

    ref = _StageB(cfg).state_dict()

    # Slice the patch embed only when the target is narrower than the pretrained DiT. This is lossy
    # (the Wan-I2V conditioning columns are dropped) and does not happen for `arch: memory_dit`,
    # whose patch embed has the same width.
    pe, ref_pe = merged.get("patch_embedding.weight"), ref.get("patch_embedding.weight")
    if pe is not None and ref_pe is not None and pe.shape[1] > ref_pe.shape[1]:
        keep = ref_pe.shape[1]
        merged["patch_embedding.weight"] = pe[:, :keep].contiguous()
        print(
            f"patch_embedding\tSLICED {tuple(pe.shape)} -> {tuple(merged['patch_embedding.weight'].shape)}"
            f"\t(dropped {pe.shape[1] - keep} Wan-I2V conditioning channels; arch={arch!r} is "
            f"{keep}-ch. Use arch=memory_dit for a lossless graft.)"
        )
    elif pe is not None and ref_pe is not None:
        print(f"patch_embedding\t{tuple(pe.shape)} -> pure copy (arch={arch!r} is {ref_pe.shape[1]}-ch)")

    # DiTBidir carries no `stream_type` embedding. If the target model has one, supply it zeroed
    # rather than leaving the random nn.Embedding init: that is N(0, 1) per element, i.e. a vector
    # of norm ~sqrt(dim) added to every token, which would perturb the transferred prior at step 1.
    # At zero the tag contributes nothing and grows from there (it still receives gradient).
    if "stream_type.weight" in ref and "stream_type.weight" not in merged:
        merged["stream_type.weight"] = torch.zeros_like(ref["stream_type.weight"])
        print(
            f"stream_type\tzero-initialised {tuple(ref['stream_type.weight'].shape)} (absent in the pretrained DiT)"
        )

    missing = sorted(set(ref) - set(merged))
    unexpected = sorted(set(merged) - set(ref))
    mismatched = sorted(k for k in set(ref) & set(merged) if ref[k].shape != merged[k].shape)

    print(f"dit  {args.dit}\t{len(dit_sd)} keys\t{_prefix_counts(dit_sd)}")
    print(f"ssm  {args.ssm}\t{len(ssm_sd)} keys")
    print(f"ref  MemoryDiT({args.config_name})\t{len(ref)} keys\t{_prefix_counts(ref)}")
    print(f"missing\t{len(missing)}\t{missing[:8]}{' ...' if len(missing) > 8 else ''}")
    print(f"unexpected\t{len(unexpected)}\t{unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")
    print(f"shape mismatch\t{len(mismatched)}\t{mismatched[:8]}{' ...' if len(mismatched) > 8 else ''}")

    assert not missing and not unexpected and not mismatched, (
        "merged state dict does not match MemoryDiT -- refusing to write. A missing `ssm.*` block "
        "means the wrong --ssm; a missing/unexpected DiT key means the pretraining and finetune configs composed "
        "different `model/dit` backbones."
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.out)

    # The absence of this sidecar is what selects maybe_resume's warm-start branch. A stale one left
    # over from a previous run would silently restore an optimizer and an old step counter.
    sidecar = args.out.with_suffix(".train_state.pt")
    if sidecar.exists():
        print(f"WARNING\t{sidecar} exists -- delete it, or the finetune will resume instead of warm-starting")

    print(
        f"wrote\t{args.out}\t({len(merged)} keys)\nlaunch the finetune with checkpoint_paths.resume={args.out}"
    )
