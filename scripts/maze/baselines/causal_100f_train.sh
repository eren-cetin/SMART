#!/usr/bin/env bash
# Train the "Causal (100F)" baseline of the Memory Maze generation table (configs/baselines/causal_100f.yaml):
# the causal DiT with a clean context of 25 latent frames (100 pixel frames), trained in the regime it is
# served in, scored at step 64000.
# Paper run: 12 GPUs, batch 6 per GPU (global batch 72).
#
#   NUM_GPUS=12 bash scripts/maze/baselines/causal_100f_train.sh
#   SMOKE=1 bash scripts/maze/baselines/causal_100f_train.sh     # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# Env:
#   NUM_GPUS   default 1
#   OUT        run folder (default outputs/baselines/causal_100f)          RUN  wandb name          SMOKE=1
#   INIT_CKPT  warm start: the EMA weights of scripts/maze/train_dit_pretrain.sh (default
#              checkpoints/maze/dit_pretrain.pt)
#   VAE        maze VAE for the eval videos (default checkpoints/maze/vae.pt)
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh

INIT_CKPT=${INIT_CKPT:-checkpoints/maze/dit_pretrain.pt}
VAE=${VAE:-checkpoints/maze/vae.pt}
train_setup outputs/baselines/causal_100f
[ ${#RESUME[@]} -gt 0 ] || need "$INIT_CKPT"

run torchrun --nproc_per_node="${NUM_GPUS:-1}" -m src.training.train_dit_causal \
  --config-name=baselines/causal_100f \
  checkpoint_paths.init_from="$INIT_CKPT" \
  evaluate.vae_path="$VAE" \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  "${MODE[@]}" "${RESUME[@]}" "$@"
