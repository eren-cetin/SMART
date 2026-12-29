#!/usr/bin/env bash
# Train the SMART generator on Minecraft (configs/minecraft/dit.yaml): the memory-conditioned MilliVid DiT-B,
# warm-started from MilliVid's released 7-frame rollout checkpoint (model.millivid_ckpt of the config) and
# reading drafts from the frozen slot memory. The paper checkpoint is step 60000 of an 80k-step schedule;
# step snapshots are pruned to the newest few, so copy step_0060000.pt aside when it appears.
# Paper run: 4 GPUs, batch 4 per GPU, gradient accumulation 4 (effective batch 64). A 24 GB GPU fits batch 2.
# The effective batch NUM_GPUS x BS x ACCUM must stay 64; ACCUM defaults to the value that gives it.
#
#   NUM_GPUS=8 bash scripts/minecraft/train_dit.sh  # 8 x 2 x 4
#   SMOKE=1 bash scripts/minecraft/train_dit.sh     # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# Env:
#   NUM_GPUS  default 1          BS  per-GPU batch (default 2)          ACCUM  gradient accumulation steps
#   OUT       run folder (default outputs/minecraft/dit)          RUN  wandb name          SMOKE=1
#   MEMORY    frozen memory (default checkpoints/minecraft/memory.pt)
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh

NUM_GPUS=${NUM_GPUS:-1}
BS=${BS:-2}
ACCUM=${ACCUM:-$((64 / (NUM_GPUS * BS)))}
MEMORY=${MEMORY:-checkpoints/minecraft/memory.pt}
train_setup outputs/minecraft/dit
need "$MEMORY"

# The smoke run is exempt: it only checks that the pipeline runs and that BS fits.
if [ "${SMOKE:-0}" != 1 ] && [ $((NUM_GPUS * BS * ACCUM)) -ne 64 ]; then
  echo "$NUM_GPUS GPUs x batch $BS x accumulation $ACCUM = $((NUM_GPUS * BS * ACCUM)), not 64" >&2
  exit 1
fi

run torchrun --nproc_per_node="$NUM_GPUS" -m src.training.train_dit_minecraft \
  --config-name=minecraft/dit \
  train.batch_size="$BS" \
  train.grad_accum_steps="$ACCUM" \
  model.memory_ckpt="$MEMORY" \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  logger.save_steps=250 \
  "${MODE[@]}" "${RESUME[@]}" "$@"
