#!/usr/bin/env bash
# Train the "GeoCache" baseline of the Memory Maze generation table: the GeoCache reimplementation on Lyra
# 2.0 (src/external/lyra, lyra_2.train) on the clean Memory Maze, scored at iteration 6000. The recipe is the
# registered experiment maze_small_ftvae_clean_v7; this script passes the warm start and gradient
# accumulation 8 (the paper value).
# Paper run: 8 GPUs, batch 1 per GPU.
#
#   INIT_CKPT=<checkpoint folder> NUM_GPUS=8 bash scripts/maze/baselines/geocache_train.sh
#   SMOKE=1 INIT_CKPT=<checkpoint folder> bash scripts/maze/baselines/geocache_train.sh   # the 50-iteration smoke experiment
#
# INIT_CKPT is a weights-only warm start from an earlier GeoCache stage (itself initialised from the
# pretrained bidirectional DiT via src/utils/export_dit_to_lyra.py), which is not released. The loader only
# logs key or shape mismatches, so check the rank-0 log on the first launch.
#
# Output: $OUT/lyra2_from_bidir/memorymaze/finetuned_ftvae_clean_v7. Rerunning resumes from its
# checkpoints/latest_checkpoint.txt, which wins over the warm start.
#
# The submodule needs the CUDA 12.8 / cuDNN 9 runtime libraries on LD_LIBRARY_PATH (transformer_engine).
# It also reads three small files of the Lyra 2.0 release from src/external/lyra/checkpoints:
#   hf download nvidia/Lyra-2.0 checkpoints/text_encoder/negative_prompt.pt checkpoints/vae/images_mean_std.pt checkpoints/vae/video_mean_std.pt --local-dir src/external/lyra
#
# Env:
#   INIT_CKPT  warm start, a checkpoint folder holding model/ (required)
#   NUM_GPUS   default 1
#   OUT        output root (default outputs/baselines/geocache)          SMOKE=1
# One node; a multi-node run passes its own torchrun rendezvous flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh

LYRA=$PWD/src/external/lyra
EXPERIMENT=maze_small_ftvae_clean_v7
ACCUM=(trainer.grad_accum_iter=8)
if [ "${SMOKE:-0}" = 1 ]; then
  EXPERIMENT=maze_small_ftvae_clean_v7_smoke
  ACCUM=()
fi
OUT=$(abs_path "${OUT:-outputs/baselines/geocache}")
INIT_CKPT=$(abs_path "${INIT_CKPT:?set INIT_CKPT to the warm-start checkpoint folder (see the header)}")
need "$INIT_CKPT/model"

# The Lyra checkpoints carry pickled configs.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export IMAGINAIRE_OUTPUT_ROOT=$OUT

cd "$LYRA"
run torchrun --nproc_per_node="${NUM_GPUS:-1}" \
  -m lyra_2.train -- -- experiment="$EXPERIMENT" checkpoint.load_path="$INIT_CKPT" "${ACCUM[@]}"
