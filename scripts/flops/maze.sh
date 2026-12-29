#!/usr/bin/env bash
# FLOPs per episode of the rows of the Memory Maze generation table (src/flops/maze_rows.py): the row's
# rollout is traced on episode 0 of each retrieval set (FLOPs depend on shapes only), every operator tagged
# by component. One GPU, about 20 minutes for the four lengths.
#
#   bash scripts/flops/maze.sh                              # SMART row
#   METHOD=causalfull bash scripts/flops/maze.sh
#
# METHOD and the table's PFLOPs at 201 / 401 / 801 / 1601:
#   smart_table           (default) SMART, 0.108 / 0.213 / 0.430 / 0.900: the cost reported in the table
#                         (memory carried incrementally, cached DiT keys sliced to the window)
#   smart_deployed        SMART as the rollout was scored (memory rebuilt every chunk): 0.145 / 0.359 / 1.009 / 3.214
#   smart_table_postturn  smart_table with the turn leg given, generating only the return leg
#   causalfull            Causal (Full), 0.117 / 0.299 / 0.850 / 2.727
#   causal100f            Causal (100F), 0.096 / 0.193 / 0.394 / 0.824
#   vae                   one encode + decode of the full clip by the maze VAE; default lengths 401 1601 3201
# The DFoT and GeoCache cells come from their evals: see scripts/maze/baselines/{dfot,geocache}_eval.sh.
#
# Output: $OUT/maze_<method>.json ("total" is the table cell x 1e15), $OUT/vae_flops_memory_maze.json.
#
# Env: METHOD (above), LENGTHS (default "201 401 801 1601"), VAE (default checkpoints/maze/vae.pt),
#      DATA (parent of the <L>x64x64 retrieval sets, default data/maze/eval), OUT (default outputs/pflops),
#      CKPT (the row's DiT checkpoint, default its file under checkpoints/),
#      RUN_DIR (METHOD=vae only: run folder or slim checkpoint naming the camera rig, default
#      checkpoints/maze/memory.pt).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup
use_bundled_cuda

METHOD=${METHOD:-smart_table}
VAE=${VAE:-checkpoints/maze/vae.pt}
DATA=${DATA:-data/maze/eval}
OUT=${OUT:-outputs/pflops}
need "$VAE"

if [ "$METHOD" = vae ]; then
  RUN_DIR=${RUN_DIR:-checkpoints/maze/memory.pt}
  DATA_ARGS=()
  for L in ${LENGTHS:-401 1601 3201}; do DATA_ARGS+=(data="$DATA/${L}x64x64"); done
  run python -m src.flops.vae run="$RUN_DIR" "${DATA_ARGS[@]}" vae="$VAE" out="$OUT/vae_flops_memory_maze.json"
else
  # shellcheck disable=SC2086  # LENGTHS is a word list
  run python -m src.flops.maze_rows "$METHOD" ${LENGTHS:-201 401 801 1601} --data "$DATA" --vae "$VAE" --out "$OUT" \
    ${CKPT:+--ckpt "$CKPT"}
fi
