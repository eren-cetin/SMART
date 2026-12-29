#!/usr/bin/env bash
# Reconstruction eval of a finetuned maze Wan-VAE against the stock one (configs/eval/vae.yaml): both encode
# and decode the same held-out scenes, and the per-scene difference is reported. Not a paper table.
#
#   bash scripts/maze/eval_vae.sh
# The clips the retrieval evals feed the VAE (forward + turn + return, longer than a raw episode):
#   REV_DATA=data/maze/eval/1601x64x64 NUM_FRAMES=3221 bash scripts/maze/eval_vae.sh
#
# Output: $OUT/eval/step_<step>/reconstruction/{metrics.json,scene_KKK/}.
#
# Env:
#   OUT         the VAE training run folder (default outputs/maze/vae, as scripts/maze/train_vae.sh writes it)
#   CKPT        a file under $OUT/checkpoints (default step_0040000.pt)
#   NUM_FRAMES  frames scored per scene (default 801; keep 4k+1)
#   REV_DATA    a retrieval set to score instead of the eval split (default null)
# Extra arguments go to Hydra (num_eval=4, metrics=reference, baseline.vae_path=null).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup
use_bundled_cuda

OUT=${OUT:-outputs/maze/vae}
CKPT=${CKPT:-step_0040000.pt}
NUM_FRAMES=${NUM_FRAMES:-801}
REV_DATA=${REV_DATA:-null}
need "$OUT/checkpoints/$CKPT"

# data.num_views is the loader's clip length and must cover num_frames, so the two are tied.
run python -m src.inference.eval_vae \
  run_dir="$OUT" \
  checkpoint="$CKPT" \
  num_frames="$NUM_FRAMES" \
  data.num_views="$NUM_FRAMES" \
  reversal_root="$REV_DATA" \
  hydra.run.dir="$OUT/eval/.hydra_runs/vae_$(basename "$CKPT" .pt)" \
  "$@"
