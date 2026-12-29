#!/usr/bin/env bash
# Train the SMART slot memory on the clean Memory Maze (16 slots, 100k steps). The recipe is the Hydra config:
#   maze/memory        (default) the memory of the maze generation table (checkpoints/maze/memory.pt)
#   maze/memory_fus45  the memory the maze DiT trained with and the "SMART-Slot Memory" row of the memory-only
#                      table (checkpoints/maze/memory_pd1.pt)
# Paper run: 12 GPUs, batch 6 per GPU (global batch 72).
#
#   bash scripts/maze/train_memory.sh
#   CONFIG=maze/memory_fus45 NUM_GPUS=12 bash scripts/maze/train_memory.sh
#   SMOKE=1 bash scripts/maze/train_memory.sh       # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# Env: CONFIG (above), NUM_GPUS (default 1), OUT (default outputs/$CONFIG), RUN (wandb name), SMOKE=1,
#      VAE (maze VAE for the eval videos, default checkpoints/maze/vae.pt).
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh

CONFIG=${CONFIG:-maze/memory}
VAE=${VAE:-checkpoints/maze/vae.pt}
need "configs/$CONFIG.yaml"
train_setup "outputs/$CONFIG" train.stop_steps=20

run torchrun --nproc_per_node="${NUM_GPUS:-1}" -m src.training.train_memory \
  --config-name="$CONFIG" \
  model.num_slots=16 \
  evaluate.vae_path="$VAE" \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  "${MODE[@]}" "${RESUME[@]}" "$@"
