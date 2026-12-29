#!/usr/bin/env bash
# Memory-only maze retrieval (configs/eval/memory.yaml): the forward leg is written to the memory and the
# return leg is rendered from the frozen store alone, with no generator. The protocol of the memory-only
# tables, at the lengths 401 / 1601 / 3201 with 250 episodes each.
#
#   bash scripts/maze/eval_memory.sh                                          # the generation table's memory, 401
#   LENGTH=1601 CKPT=checkpoints/maze/memory_pd1.pt bash scripts/maze/eval_memory.sh
#   N=4 TAG=_check bash scripts/maze/eval_memory.sh                           # first 4 episodes
# The "SMART-Slot Memory" row of the memory-only table is checkpoints/maze/memory_pd1.pt.
#
# Output: $OUT/eval/step_<step>/retrieval_${LENGTH}_n${N}${TAG}/metrics.json (+ scene folders for the first VIZ
# episodes). The paper cells are curves.coarse.reference.mean (psnr_frame_avg, ssim, lpips). metrics.json is
# written after the last episode.
#
# Env:
#   LENGTH  forward-leg length of the retrieval set: 401 (default) | 1601 | 3201
#   CKPT    memory checkpoint (default checkpoints/maze/memory.pt). For a training run: OUT=<run folder> and
#           CKPT=<file name under its checkpoints/>
#   VAE     maze VAE (default checkpoints/maze/vae.pt)
#   DATA    retrieval set (default data/maze/eval/${LENGTH}x64x64)
#   OUT     output folder (default outputs/eval/maze/<checkpoint name>)
#   N       episodes (default 250)        VIZ  episodes with scene folders and videos (default 4)
#   TAG     appended to the result folder (default empty)        FORCE=1  overwrite an existing metrics.json
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup
use_bundled_cuda
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LENGTH=${LENGTH:-401}
CKPT=${CKPT:-checkpoints/maze/memory.pt}
VAE=${VAE:-checkpoints/maze/vae.pt}
DATA=${DATA:-data/maze/eval/${LENGTH}x64x64}
OUT=${OUT:-outputs/eval/maze/$(basename "$CKPT" .pt)}
N=${N:-250}
VIZ=${VIZ:-4}
SUFFIX="_${LENGTH}_n${N}${TAG:-}"

[ -f "$OUT/checkpoints/$CKPT" ] || need "$CKPT"
need "$VAE"
need "$DATA"
refuse_existing "$OUT"/eval/step_*/retrieval"$SUFFIX"/metrics.json
mkdir -p "$OUT"

run python -m src.tasks.eval_memory \
  run_dir="$OUT" \
  checkpoint="$CKPT" \
  vae_path="$VAE" \
  num_eval_scenes="$N" \
  viz_scenes="$VIZ" \
  data_root="$DATA" \
  out_suffix="$SUFFIX" \
  hydra.run.dir="$OUT/eval/.hydra_runs/retrieval$SUFFIX" \
  "$@"
