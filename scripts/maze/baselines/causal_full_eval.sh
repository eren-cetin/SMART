#!/usr/bin/env bash
# "Causal (Full)" row of the Memory Maze generation table (configs/eval/maze_causal.yaml): the causal DiT with
# attention over the full clean history. The forward leg and the turn are its context, the return leg is
# generated and scored. Lengths 201 / 401 / 801 / 1601, 250 episodes each, one process per length (FID / FVD
# are one reduce over all episodes).
#
#   bash scripts/maze/baselines/causal_full_eval.sh                   # 201
#   LENGTH=1601 bash scripts/maze/baselines/causal_full_eval.sh
#   N=4 TAG=_check bash scripts/maze/baselines/causal_full_eval.sh    # first 4 episodes
#
# Output: $OUT/eval/step_<step>/retrieval_causal_bwd_${LENGTH}_n${N}${TAG}/metrics.json. The paper cells are
# the gen curve; PSNR is psnr_frame_avg (the mean of per-frame dB), not reference.mean.psnr. metrics.json is
# written after the last episode.
#
# Env:
#   LENGTH  forward-leg length of the retrieval set: 201 (default) | 401 | 801 | 1601
#   CKPT    checkpoint (default checkpoints/baselines/causal_full.pt). For a training run: OUT=<run folder> and
#           CKPT=<file name under its checkpoints/>
#   VAE     maze VAE (default checkpoints/maze/vae.pt)
#   DATA    retrieval set (default data/maze/eval/${LENGTH}x64x64)
#   OUT     output folder (default outputs/eval/baselines/causal_full)
#   N       episodes (default 250)        VIZ  episodes with scene folders and videos (default 4)
#   TAG     appended to the result folder (default empty)        FORCE=1  overwrite an existing metrics.json
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh
env_setup
use_bundled_cuda

LENGTH=${LENGTH:-201}
CKPT=${CKPT:-checkpoints/baselines/causal_full.pt}
VAE=${VAE:-checkpoints/maze/vae.pt}
DATA=${DATA:-data/maze/eval/${LENGTH}x64x64}
OUT=${OUT:-outputs/eval/baselines/causal_full}
N=${N:-250}
VIZ=${VIZ:-4}
SUFFIX="_bwd_${LENGTH}_n${N}${TAG:-}"

[ -f "$OUT/checkpoints/$CKPT" ] || need "$CKPT"
need "$VAE"
need "$DATA"
refuse_existing "$OUT"/eval/step_*/retrieval_causal"$SUFFIX"/metrics.json
mkdir -p "$OUT"

run python -m src.tasks.eval_maze_causal \
  run_dir="$OUT" \
  checkpoint="$CKPT" \
  vae_path="$VAE" \
  num_eval_scenes="$N" \
  viz_scenes="$VIZ" \
  turn_in_memory=true \
  teacher_forced=false \
  ctx_residual_t=0.0 \
  context_window=null \
  rolling_cache=false \
  data_root="$DATA" \
  prefill_frames=48 \
  out_suffix="$SUFFIX" \
  hydra.run.dir="$OUT/eval/.hydra_runs/retrieval_causal$SUFFIX" \
  "$@"
