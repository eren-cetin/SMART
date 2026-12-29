#!/usr/bin/env bash
# Train the SMART generator on Memory Maze (configs/maze/dit.yaml): the memory-conditioned DiT reading drafts
# from the frozen slot memory. The paper checkpoint is step 14000 of a 100k-step schedule; step snapshots are
# pruned to the newest few, so copy step_0014000.pt aside when it appears.
# Paper run: 4 GPUs, batch 10 per GPU (global batch 40). A 24 GB GPU fits batch 5, so the default here is
# BS=5 for 8 GPUs; keep NUM_GPUS x BS = 40.
#
#   NUM_GPUS=8 bash scripts/maze/train_dit.sh
#   SMOKE=1 bash scripts/maze/train_dit.sh          # 20 steps, offline wandb, run folder ${OUT}_smoke
#
# The first launch starts from INIT_CKPT, the pretrained bidirectional DiT with the frozen memory grafted in.
# When that file is missing it is built from PRETRAIN and MEMORY.
#
# Env:
#   NUM_GPUS   default 1                    BS  per-GPU batch (default 5)
#   OUT        run folder (default outputs/maze/dit)          RUN  wandb name          SMOKE=1
#   MEMORY     frozen memory (default checkpoints/maze/memory_pd1.pt)
#   PRETRAIN   EMA weights of the bidirectional pretraining (default checkpoints/maze/dit_pretrain.pt)
#   INIT_CKPT  the graft (default $OUT/init.pt)
#   VAE        maze VAE for the eval videos (default checkpoints/maze/vae.pt)
# Rerunning resumes from $OUT/checkpoints/latest.pt. Extra arguments go to Hydra.
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh

BS=${BS:-5}
MEMORY=${MEMORY:-checkpoints/maze/memory_pd1.pt}
PRETRAIN=${PRETRAIN:-checkpoints/maze/dit_pretrain.pt}
VAE=${VAE:-checkpoints/maze/vae.pt}
train_setup outputs/maze/dit
INIT_CKPT=${INIT_CKPT:-$OUT/init.pt}
need "$MEMORY"

# A checkpoint of this run always wins, so the graft is used once, on the first launch. It has no train-state
# sidecar: the trainer loads its weights strictly and starts a fresh optimizer at step 1.
if [ ${#RESUME[@]} -eq 0 ]; then
  if [ ! -f "$INIT_CKPT" ]; then
    need "$PRETRAIN"
    run python -m src.utils.graft_dit_into_full \
      --dit "$PRETRAIN" --ssm "$MEMORY" --out "$INIT_CKPT" --config-name maze/dit
  fi
  RESUME=("checkpoint_paths.resume=$INIT_CKPT")
fi

run torchrun --nproc_per_node="${NUM_GPUS:-1}" -m src.training.train_dit_maze \
  --config-name=maze/dit \
  train.batch_size="$BS" \
  model.memory_ckpt="$MEMORY" \
  evaluate.vae_path="$VAE" \
  logger.name="$RUN" \
  hydra.run.dir="$OUT" \
  "${MODE[@]}" "${RESUME[@]}" "$@"
