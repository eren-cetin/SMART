#!/usr/bin/env bash
# "Causal (7F)" row of the Minecraft generation table (configs/eval/minecraft_baselines.yaml): MilliVid's
# released 7-frame full-resolution rollout (full_resolution_rollout_192k.ckpt, method "full_res": 7 context
# and 7 denoised frames) through its authors' sampling code (src/external/millivid), scored with this repo's
# metric suite. 256 ground-truth context frames, frames [256, 2048) generated with 50 steps, on the
# 240-episode LoopCraft test set, in the same contiguous episode blocks as scripts/minecraft/eval_dit.sh.
# This checkpoint is also the warm start of the SMART Minecraft DiT.
# Paper run: 12 shards of 20 episodes (5 batches of 4), one GPU each (about 4 minutes per episode), then the
# merge.
#
#   for i in $(seq 0 11); do NUM_SHARDS=12 SHARD=$i bash scripts/minecraft/baselines/causal_7f_eval.sh; done
#   METHOD=full_res NUM_SHARDS=12 bash scripts/minecraft/baselines/merge.sh
# First 4 episodes (the first batch of shard 0; the noise is drawn per batch of 4):
#   N=4 TAG=_check bash scripts/minecraft/baselines/causal_7f_eval.sh
#
# The batch size stays at the config's 4: upstream draws its noise over the whole batch, so the batch an
# episode sits in is part of its sample. A rerun continues after the last finished batch.
# Output: $OUT/shard<i>of<K>/seg*.pt, videos in $OUT/videos; the merge writes $OUT/merged.
#
# Env:
#   NUM_SHARDS  default 1          SHARD  this process's shard (default 0)
#   N           episodes (default 240, the whole set)          TAG  appended to the output folder
#   DATA        test set (default data/loopcraft/eval/2048x256x256)
#   OUT         output folder (default outputs/eval/minecraft/causal_7f${TAG})
#   VIDEOS      save the episode videos (default true, about 15 MB per episode)
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."  # the config resolves the MilliVid files through ${oc.env:PWD}
source scripts/utils.sh
env_setup
use_bundled_cuda
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

METHOD=full_res
NUM_SHARDS=${NUM_SHARDS:-1}
SHARD=${SHARD:-0}
N=${N:-240}
DATA=$(abs_path "${DATA:-data/loopcraft/eval/2048x256x256}")
OUT=$(abs_path "${OUT:-outputs/eval/minecraft/causal_7f${TAG:-}}")
need "$DATA/scene_keys.json"

DROP=()
for m in millivid framepack full_res; do
  if [ "$m" != "$METHOD" ]; then DROP+=("~methods.$m"); fi
done

# tmp_root is specific to this run, so two runs on one machine do not share temporary files.
run python -m src.tasks.eval_minecraft_baselines \
  data=loopcraft_pixel_256_test2048_filtered_close_chamfer \
  "data.roots=[$DATA]" \
  "data.eval_roots=[$DATA]" \
  "${DROP[@]}" \
  test_num_frames=2048 \
  first_denoised_frame=256 \
  num_eval_scenes="$N" \
  num_shards="$NUM_SHARDS" \
  shard_id="$SHARD" \
  episode_map="$DATA/scene_keys.json" \
  save_videos="${VIDEOS:-true}" \
  out_dir="$OUT" \
  tmp_root="${TMPDIR:-/tmp}/smart-baselines-$(basename "$OUT")" \
  "$@"
