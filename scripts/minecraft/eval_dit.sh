#!/usr/bin/env bash
# SMART row of the Minecraft generation table (configs/eval/minecraft_generation.yaml): the MilliVid protocol
# on the memory-conditioned DiT. 256 ground-truth context frames, frames [256, 2048) generated with 50 DDIM
# steps, bands 1-64 / 65-256 / 257-768 / 769-1792, on the 240-episode LoopCraft test set.
# Paper run: 12 shards of 20 episodes, one GPU each (about 9 minutes per episode), then the merge.
#
#   for i in $(seq 0 11); do NUM_SHARDS=12 SHARD=$i bash scripts/minecraft/eval_dit.sh; done
#   NUM_SHARDS=12 bash scripts/minecraft/merge_dit.sh
# First 4 episodes (the first 4 of shard 0; the noise is seeded per episode):
#   N=4 TAG=_check bash scripts/minecraft/eval_dit.sh && TAG=_check bash scripts/minecraft/merge_dit.sh
#
# Shards are contiguous episode blocks. A finished shard is skipped unless FORCE=1; its metrics.json and
# shard_state.pt are written after its last episode.
# Output: $OUT/shard<i>of<K>/{metrics.json,shard_state.pt,scene_*/}; the merge writes $OUT/merged.
#
# Env:
#   NUM_SHARDS  default 1          SHARD  this process's shard (default 0)
#   N           episodes (default 240, the whole set)          TAG  appended to the output folder
#   CKPT        DiT checkpoint (default checkpoints/minecraft/dit.pt). For a training run: RUN_DIR=<run folder>
#               and CKPT=<file name under its checkpoints/>
#   MEMORY      memory checkpoint (default checkpoints/minecraft/memory.pt)
#   DATA        test set (default data/loopcraft/eval/2048x256x256)
#   OUT         output folder (default outputs/eval/minecraft/dit${TAG})
#   VIDEOS      save the scene videos (default true, about 1.1 GB per 20 episodes)          FORCE=1
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # the configs resolve the MilliVid files through ${oc.env:PWD}
source scripts/utils.sh
env_setup
use_bundled_cuda
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NUM_SHARDS=${NUM_SHARDS:-1}
SHARD=${SHARD:-0}
N=${N:-240}
CKPT=${CKPT:-checkpoints/minecraft/dit.pt}
MEMORY=${MEMORY:-checkpoints/minecraft/memory.pt}
DATA=${DATA:-data/loopcraft/eval/2048x256x256}
OUT=${OUT:-outputs/eval/minecraft/dit${TAG:-}}
RUN_DIR=${RUN_DIR:-$OUT}
SHARD_DIR="$OUT/shard${SHARD}of${NUM_SHARDS}"

[ -f "$RUN_DIR/checkpoints/$CKPT" ] || need "$CKPT"
need "$MEMORY"
need "$DATA/scene_keys.json"
if [ -f "$SHARD_DIR/shard_state.pt" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "shard $SHARD already finished ($SHARD_DIR/shard_state.pt); FORCE=1 reruns it"
  exit 0
fi
mkdir -p "$RUN_DIR"

# data= sets the clip length (2048 frames) and the loader settings of the test set; every episode of the set
# is kept, and episode_map names the positional scene ids.
run python -m src.tasks.eval_minecraft_generation \
  run_dir="$RUN_DIR" \
  checkpoint="$CKPT" \
  +memory_ckpt="$MEMORY" \
  data=loopcraft_pixel_256_test2048_filtered_close_chamfer \
  "data.roots=[$DATA]" \
  "data.eval_roots=[$DATA]" \
  first_denoised_frame=256 \
  num_eval_scenes="$N" \
  num_shards="$NUM_SHARDS" \
  shard_id="$SHARD" \
  episode_map="$DATA/scene_keys.json" \
  save_videos="${VIDEOS:-true}" \
  out_suffix="_t2048f_shard${SHARD}of${NUM_SHARDS}" \
  out_dir="$SHARD_DIR" \
  hydra.run.dir="$SHARD_DIR/.hydra_run" \
  "$@"
