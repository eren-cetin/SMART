#!/usr/bin/env bash
# Merge the shards of scripts/minecraft/eval_dit.sh into one metrics.json: band means are taken over the
# pooled per-frame curves and FID / FVD are reduced once from the summed Frechet statistics, which is what one
# unsharded run reports. CPU only.
#
#   NUM_SHARDS=12 bash scripts/minecraft/merge_dit.sh
#
# Output: $OUT/merged/metrics.json. The paper cells of the SMART row are aggregate.reference.gen (psnr, ssim,
# lpips per band) and aggregate.distribution.gen (fid, fvd).
#
# Env: NUM_SHARDS (default 1), TAG, OUT (default outputs/eval/minecraft/dit${TAG}), FORCE=1, as in eval_dit.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup

NUM_SHARDS=${NUM_SHARDS:-1}
OUT=${OUT:-outputs/eval/minecraft/dit${TAG:-}}

SHARDS=()
for i in $(seq 0 $((NUM_SHARDS - 1))); do
  need "$OUT/shard${i}of${NUM_SHARDS}/shard_state.pt"
  SHARDS+=("$OUT/shard${i}of${NUM_SHARDS}")
done
refuse_existing "$OUT/merged/metrics.json"

run python -m src.tasks.merge_millivid_shards out="$OUT/merged" shards="$(IFS=,; echo "${SHARDS[*]}")"
