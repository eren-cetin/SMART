#!/usr/bin/env bash
# Train the SMART slot memory on LoopCraft (configs/minecraft/memory.yaml): MilliVid latents at stride 1,
# 601-frame windows, 16 slots, 100k steps. The memory the Minecraft DiT reads
# (checkpoints/minecraft/memory.pt).
# Paper run: 12 GPUs, batch 1 per GPU (global batch 12).
#
#   NUM_GPUS=12 bash scripts/minecraft/train_memory.sh
#   SMOKE=1 bash scripts/minecraft/train_memory.sh  # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# Env: NUM_GPUS (default 1), OUT (default outputs/minecraft/memory), RUN (wandb name), SMOKE=1.
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh

train_setup outputs/minecraft/memory train.stop_steps=20

run torchrun --nproc_per_node="${NUM_GPUS:-1}" -m src.training.train_memory \
  --config-name=minecraft/memory \
  model.num_slots=16 \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  "${MODE[@]}" "${RESUME[@]}" "$@"
