#!/usr/bin/env bash
# "DFoT" row of the Memory Maze generation table: the pose-conditioned DFoT baseline (src/external/dfot,
# experiment=video_retrieval) generating the return leg with a sliding window of 50 context tokens, 50 DDIM
# steps and history guidance. Lengths 201 / 401 / 801 / 1601, 250 episodes each, one process per length
# (FID / FVD are one reduce over all episodes).
#
#   bash scripts/maze/baselines/dfot_eval.sh                          # 201
#   LENGTH=1601 bash scripts/maze/baselines/dfot_eval.sh
#   N=4 TAG=_check bash scripts/maze/baselines/dfot_eval.sh           # first 4 episodes
# FLOPs per episode (the table's PFLOPs cell) are cost.flops.total of metrics.json, traced on one extra
# rollout of episode 0; one episode is enough for them:
#   N=1 VIZ=1 TAG=_pflops FORCE=1 bash scripts/maze/baselines/dfot_eval.sh
#
# Output: $OUT/eval/step_<step>/retrieval_dfot_${LENGTH}_c50_n${N}${TAG}/{metrics.json,run.json}. The paper
# cells are the gen curve; PSNR is psnr_frame_avg (the mean of per-frame dB), not reference.mean.psnr.
# metrics.json is written after the last episode.
#
# Env:
#   LENGTH  forward-leg length of the retrieval set: 201 (default) | 401 | 801 | 1601
#   CKPT    DFoT checkpoint (default checkpoints/baselines/dfot.ckpt)
#   VAE     maze VAE (default checkpoints/maze/vae.pt)
#   DATA    retrieval set (default data/maze/eval/${LENGTH}x64x64)
#   OUT     output folder (default outputs/eval/baselines/dfot)
#   N       episodes (default 250)        VIZ  episodes with scene folders and videos (default 8)
#   TAG     appended to the result folder (default empty)        FORCE=1  overwrite an existing metrics.json
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh
use_bundled_cuda

REPO=$PWD
DFOT=$REPO/src/external/dfot
LENGTH=${LENGTH:-201}
CKPT=$(abs_path "${CKPT:-checkpoints/baselines/dfot.ckpt}")
VAE=$(abs_path "${VAE:-checkpoints/maze/vae.pt}")
DATA=$(abs_path "${DATA:-data/maze/eval/${LENGTH}x64x64}")
OUT=$(abs_path "${OUT:-outputs/eval/baselines/dfot}")
N=${N:-250}
VIZ=${VIZ:-8}
SUFFIX="_${LENGTH}_c50_n${N}${TAG:-}"

need "$CKPT"
need "$VAE"
need "$DATA"
refuse_existing "$OUT"/eval/step_*/retrieval_dfot"$SUFFIX"/metrics.json
mkdir -p "$OUT"

# SMART_ROOT is the name under which the submodule reads this repo's root. The submodule goes first on
# PYTHONPATH (its utils/ and datasets/ must win), and this repo's src/ is never on it (its utils/ would
# shadow the submodule's).
export SMART_ROOT=$REPO PYTHONUNBUFFERED=1
export PYTHONPATH="$DFOT:$REPO:$REPO/src/external/wan${PYTHONPATH:+:$PYTHONPATH}"

# The backbone is spelled out key by key. hydra.run.dir is two levels below a per-run folder because DFoT
# re-creates a "latest-run" link in the grandparent of its run dir at startup.
cd "$DFOT"
run python -m main +name=retrieval_"$LENGTH" dataset=memory_maze algorithm=dfot_video_pose \
  experiment=video_retrieval \
  algorithm.backbone=null ++algorithm.backbone.name=dit3d_prope ++algorithm.backbone.variant=full \
  ++algorithm.backbone.pos_emb_type=prope ++algorithm.backbone.patch_size=1 \
  ++algorithm.backbone.hidden_size=1024 ++algorithm.backbone.depth=13 ++algorithm.backbone.num_heads=8 \
  ++algorithm.backbone.mlp_ratio=4.0 ++algorithm.backbone.use_gradient_checkpointing=True \
  ++algorithm.backbone.use_fourier_noise_embedding=True ++algorithm.backbone.rerope_last_k_temporal=40 \
  ++algorithm.backbone.trans_scale=1.0 \
  '++algorithm.backbone.conditioning={modeling: film, type: ${algorithm.camera_pose_conditioning.type}, dim: null}' \
  ++algorithm.backbone.external_cond_dropout=0.0 algorithm.camera_pose_conditioning.type=prope \
  load="$CKPT" +skip_download=true wandb.mode=disabled \
  hydra.run.dir="$OUT/eval/.hydra_runs/retrieval_dfot${SUFFIX}/runs/$(date +%Y%m%d_%H%M%S)" \
  experiment.retrieval.run_dir="$OUT" \
  experiment.retrieval.data_root="$DATA" \
  experiment.retrieval.out_suffix="$SUFFIX" experiment.retrieval.num_eval_scenes="$N" \
  algorithm.tasks.prediction.sliding_context_len=50 experiment.retrieval.use_ema=false \
  experiment.retrieval.viz_scenes="$VIZ" \
  algorithm.vae.path="$VAE" \
  "$@"
