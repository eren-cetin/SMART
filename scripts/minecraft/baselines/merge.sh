#!/usr/bin/env bash
# Merge the shards of one released-baseline eval ({millivid,framepack,causal_7f}_eval.sh) into one
# metrics.json: band means over the pooled per-frame curves and per-band FID / FVD from the summed Frechet
# statistics, which is what one unsharded run reports. When the merged SMART result exists, its row is
# printed beside and the two episode sets are compared. CPU only.
#
#   METHOD=millivid NUM_SHARDS=12 bash scripts/minecraft/baselines/merge.sh
#
# Output: $OUT/merged/metrics.json, log $OUT/logs/merge.log. The paper cells are aggregate.<method>.reference
# (psnr, ssim, lpips per band) and aggregate.<method>.distribution (fid, fvd).
#
# Env:
#   METHOD      millivid | framepack | full_res (required; full_res is the "Causal (7F)" row)
#   NUM_SHARDS  default 1          N  episodes (default 240)          TAG, OUT  as in the eval scripts
#   SMART       merged SMART metrics.json to print beside (default outputs/eval/minecraft/dit/merged/metrics.json,
#               used at N=240 only)          FORCE=1  overwrite an existing merge
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/utils.sh
env_setup

case "${METHOD:?set METHOD (millivid / framepack / full_res)}" in
  millivid) NAME=millivid ;;
  framepack) NAME=framepack ;;
  full_res) NAME=causal_7f ;;
  *)
    echo "METHOD must be millivid / framepack / full_res, got $METHOD" >&2
    exit 1
    ;;
esac
NUM_SHARDS=${NUM_SHARDS:-1}
N=${N:-240}
OUT=${OUT:-outputs/eval/minecraft/${NAME}${TAG:-}}
SMART=${SMART:-outputs/eval/minecraft/dit/merged/metrics.json}

for i in $(seq 0 $((NUM_SHARDS - 1))); do
  need "$OUT/shard${i}of${NUM_SHARDS}"
done
refuse_existing "$OUT/merged/metrics.json"
SMART_ARG=()
if [ "$N" = 240 ] && [ -f "$SMART" ]; then SMART_ARG=(smart="$SMART"); fi

mkdir -p "$OUT/logs"
run python -m src.tasks.merge_millivid_baselines out_dir="$OUT" out="$OUT/merged" "${SMART_ARG[@]}" \
  2>&1 | tee "$OUT/logs/merge.log"
# A shard that stopped early still merges, with fewer episodes: fail instead.
if [ "${DRY_RUN:-0}" != 1 ]; then
  GOT=$(grep -oE "segments, [0-9]+ episodes" "$OUT/logs/merge.log" | grep -oE "[0-9]+ episodes" | grep -oE "[0-9]+" || true)
  if [ "${GOT:-0}" -ne "$N" ]; then
    echo "merged ${GOT:-0} episodes, expected $N: rerun the short shards" >&2
    exit 1
  fi
fi
