#!/usr/bin/env bash
# "GeoCache (GT-D)" row of the Memory Maze generation table: the GeoCache reimplementation on Lyra 2.0
# (src/external/lyra, lyra_2/tasks/retrieval.py). Its spatial cache is filled from the forward leg and the
# return leg is generated autoregressively, with simulator depth for the rollout. Lengths 201 / 401 / 801 /
# 1601, 250 episodes each, one process per length (FID / FVD are one reduce over all episodes).
#
#   bash scripts/maze/baselines/geocache_eval.sh                      # 201
#   LENGTH=1601 bash scripts/maze/baselines/geocache_eval.sh
#   N=4 TAG=_check bash scripts/maze/baselines/geocache_eval.sh       # first 4 episodes
# FLOPs per episode (the table's PFLOPs cell) are cost.flops.total of per_frame_psnr.json (the first chunk
# traced, times the chunk count); one episode is enough for them:
#   N=1 VIZ=1 TAG=_pflops FORCE=1 bash scripts/maze/baselines/geocache_eval.sh
#
# Output: $OUT/eval/generate_reverse_6000/generate_reverse/step006000_recall${LENGTH}_ar_gt${TAG}/per_frame_psnr.json
# (there is no metrics.json). The paper cells are image_metrics.gen (psnr is the mean of per-frame dB) and
# distribution.gen.
#
# The submodule needs the CUDA 12.8 / cuDNN 9 runtime libraries on LD_LIBRARY_PATH (transformer_engine), so
# the inherited one is kept. It also reads three small files of the Lyra 2.0 release from
# src/external/lyra/checkpoints:
#   hf download nvidia/Lyra-2.0 checkpoints/text_encoder/negative_prompt.pt checkpoints/vae/images_mean_std.pt checkpoints/vae/video_mean_std.pt --local-dir src/external/lyra
#
# Env:
#   LENGTH  forward-leg length of the retrieval set: 201 (default) | 401 | 801 | 1601
#   CKPT    checkpoint folder holding model/ (default checkpoints/baselines/geocache/iter_000006000)
#   DATA    parent folder of the <L>x64x64 retrieval sets (default data/maze/eval)
#   OUT     output folder (default outputs/eval/baselines/geocache)
#   N       episodes (default 250)        VIZ  episodes with scene folders and videos (default 1)
#   TAG     appended to the result folder (default empty)        FORCE=1  overwrite an existing result
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh

LYRA=$PWD/src/external/lyra
LENGTH=${LENGTH:-201}
CKPT=$(abs_path "${CKPT:-checkpoints/baselines/geocache/iter_000006000}")
DATA=$(abs_path "${DATA:-data/maze/eval}")
OUT=$(abs_path "${OUT:-outputs/eval/baselines/geocache}")
N=${N:-250}
VIZ=${VIZ:-1}
SUFFIX="_ar_gt${TAG:-}"

need "$CKPT/model"
need "$DATA/${LENGTH}x64x64"
refuse_existing "$OUT"/eval/generate_reverse_6000/generate_reverse/step*_recall"${LENGTH}${SUFFIX}"/per_frame_psnr.json

# The Lyra checkpoints carry pickled configs.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1

cd "$LYRA"
run python -m lyra_2.tasks.retrieval --experiment maze_small_ftvae_clean_v7 \
  --checkpoint "$CKPT" --exp-root "$OUT" --eval-subdir generate_reverse_6000 \
  --num-retrieval-views 3 --masked-regions seen,unseen --viz-scenes "$VIZ" --num-scenes "$N" \
  --variant "$LENGTH" --depth-backend gt --maze-depth-checkpoint checkpoint_final --out-suffix "$SUFFIX" \
  --data-root "$DATA"
