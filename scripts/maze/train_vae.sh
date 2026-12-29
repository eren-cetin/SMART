#!/usr/bin/env bash
# Finetune the Wan2.1 VAE on the clean 64x64 Memory Maze render (configs/maze/vae.yaml): the VAE of every
# maze model of the paper, taken at step 40000. Cold start from the stock Wan2.1 VAE at the path
# configs/model/vae/pretrained.yaml names.
# Paper run: 8 GPUs, batch 3 per GPU (global batch 24).
#
#   bash scripts/maze/train_vae.sh
#   NUM_GPUS=8 bash scripts/maze/train_vae.sh
#   SMOKE=1 bash scripts/maze/train_vae.sh          # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# The encoder is trained too, so the latent space is new: measure the latent statistics of the chosen
# checkpoint (python -m src.model.vae.measure_latent_stats --vae-path <checkpoint>), put them into
# configs/model/vae/finetuned_maze64_clean.yaml and encode the shards (scripts/data/encode_maze.sh) before a
# memory or a DiT trains.
#
# Env: NUM_GPUS (default 1), OUT (default outputs/maze/vae), RUN (wandb name), SMOKE=1.
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh

train_setup outputs/maze/vae train.stop_steps=20

run torchrun --nproc_per_node="${NUM_GPUS:-1}" -m src.training.train_vae \
  data=maze_pixel_clean \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  "${MODE[@]}" "${RESUME[@]}" "$@"
