#!/usr/bin/env bash
# Bidirectional pretraining of the maze DiT (configs/maze/dit_pretrain.yaml): the camera-conditioned backbone,
# no memory. Its EMA weights ($OUT/checkpoints/latest.ema.pt) are the warm start of the maze DiT
# (scripts/maze/train_dit.sh) and of the Causal baselines.
# Paper run: 12 GPUs, batch 8 per GPU (global batch 96); the Causal baselines started from the EMA at step 48000.
#
#   bash scripts/maze/train_dit_pretrain.sh
#   NUM_GPUS=12 bash scripts/maze/train_dit_pretrain.sh
#   SMOKE=1 bash scripts/maze/train_dit_pretrain.sh  # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# Env: NUM_GPUS (default 1), OUT (default outputs/maze/dit_pretrain), RUN (wandb name), SMOKE=1,
#      VAE (maze VAE for the eval videos, default checkpoints/maze/vae.pt).
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh

VAE=${VAE:-checkpoints/maze/vae.pt}
train_setup outputs/maze/dit_pretrain

run torchrun --nproc_per_node="${NUM_GPUS:-1}" -m src.training.train_dit_pretrain \
  --config-name=maze/dit_pretrain \
  train.batch_size=8 \
  evaluate.vae_path="$VAE" \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  "${MODE[@]}" "${RESUME[@]}" "$@"
