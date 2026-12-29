#!/usr/bin/env bash
# Train the "DFoT" baseline of the Memory Maze generation table: the reference DFoT implementation
# (src/external/dfot) on the maze Wan-VAE latents, with camera PRoPE, the revisit-weighted loss and
# "uniform future" noise; 30 subepochs of 2500 steps = 75k steps on a cosine schedule.
# Paper run: 12 GPUs, 8 clips per GPU (global batch 96).
#
#   WARM=<checkpoint> bash scripts/maze/baselines/dfot_train.sh
#   SMOKE=1 WARM=<checkpoint> bash scripts/maze/baselines/dfot_train.sh   # 20 steps, one validation batch, offline wandb
# The offline wandb logger of the smoke run needs one extra package: pip install wandb-osh==1.2.2
#
# WARM is a weights-only warm start from earlier DFoT training stages, which is not released; the script
# documents the final training stage.
#
# Lightning starts one process per visible GPU. Rerunning resumes from the newest epoch checkpoint under
# $OUT/checkpoints, in the same wandb run when its id is on disk.
#
# Env:
#   WARM          weights-only warm start (required on the first launch)
#   NUM_GPUS      visible GPUs (default 1; sizes the smoke run)          NUM_NODES  default 1
#   OUT           run folder (default outputs/baselines/dfot)          RUN  wandb name          SMOKE=1
#   VAE           maze VAE for the validation videos (default checkpoints/maze/vae.pt)
#   WANDB_ENTITY  wandb entity (default: the submodule's config)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh

REPO=$PWD
DFOT=$REPO/src/external/dfot
BS=8  # clips per GPU; 8 x 12 GPUs = the recipe's global batch 96
VAE=$(abs_path "${VAE:-checkpoints/maze/vae.pt}")
OUT=$(abs_path "${OUT:-outputs/baselines/dfot}")
if [ "${SMOKE:-0}" = 1 ]; then
  OUT="${OUT}_smoke"
  MODE=(wandb.mode=offline debug=true experiment.training.max_epochs=1
    dataset.subdataset_size=$((20 * BS * ${NUM_GPUS:-1})) experiment.validation.limit_batch=1)
else
  MODE=(wandb.mode=online)
fi
RUN=${RUN:-baselines_$(basename "$OUT")}
ENTITY=()
if [ -n "${WANDB_ENTITY:-}" ]; then ENTITY=(wandb.entity="$WANDB_ENTITY"); fi

CKPT=$(ls -t "$OUT"/checkpoints/*.ckpt 2>/dev/null | head -1 || true)
if [ -n "$CKPT" ]; then
  RESUME=(load="$CKPT")
  if [ -f "$OUT/wandb_id" ]; then RESUME+=(resume="$(cat "$OUT/wandb_id")"); fi
else
  WARM=$(abs_path "${WARM:?set WARM to the warm-start checkpoint (see the header)}")
  need "$WARM"
  RESUME=(load="$WARM")  # weights only: fresh optimizer, schedule and wandb run
fi

# SMART_ROOT is the name under which the submodule reads this repo's root. The submodule goes first on
# PYTHONPATH, and this repo's src/ is never on it (its utils/ would shadow the submodule's).
export SMART_ROOT=$REPO PYTHONUNBUFFERED=1
export PYTHONPATH="$DFOT:$REPO:$REPO/src/external/wan${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$DFOT"
run python -m main \
  +name="$RUN" \
  dataset=memory_maze \
  algorithm=dfot_video_pose \
  experiment=video_generation \
  algorithm/backbone=dit3d_prope_maze \
  hydra.run.dir="$OUT" \
  experiment.num_nodes="${NUM_NODES:-1}" \
  experiment.training.batch_size="$BS" \
  "${ENTITY[@]}" \
  wandb.project=dfot_maze \
  wandb.log_model=false \
  +skip_download=true \
  algorithm.camera_pose_conditioning.type=prope dataset.revisit_weight=8.0 \
  algorithm.lr_scheduler.num_warmup_steps=2000 experiment.training.max_epochs=30 \
  algorithm.uniform_future.enabled=true algorithm.uniform_future.random_context=true \
  "${MODE[@]}" \
  "${RESUME[@]}" \
  algorithm.lr_scheduler.name=cosine +algorithm.lr_scheduler.num_training_steps=75000 \
  algorithm.vae.path="$VAE" \
  "$@"
