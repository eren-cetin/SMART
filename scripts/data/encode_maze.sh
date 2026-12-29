#!/usr/bin/env bash
# Encode the raw clean Memory Maze shards into the latent shards the maze memory and DiTs train on
# (configs/data_prep/encode_maze.yaml): every 401-frame window at stride 50 through the maze VAE, 101 latent
# frames per window. Input and output folders are the ones the config names.
#
#   NUM_GPUS=8 bash scripts/data/encode_maze.sh               # train split
#   STAGE=eval NUM_GPUS=8 bash scripts/data/encode_maze.sh    # held-out split (the config's data.eval_roots)
#   bash scripts/data/encode_maze.sh max_scenes=40            # smoke
#
# Encoding into a populated folder appends: a process counts the samples already there and skips that many.
# Delete the folder first for a fresh encode. The latent statistics of the config (model/vae group) must be
# those of the VAE.
#
# Env: NUM_GPUS (default 1), STAGE (train | eval), VAE (maze VAE, default checkpoints/maze/vae.pt).
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=4

NUM_GPUS=${NUM_GPUS:-1}
VAE=${VAE:-checkpoints/maze/vae.pt}
MODULE=src.data.preprocess.encode_dataset.generate_encoded_dataset
need "$VAE"

# stage names the output subfolder only; the input always comes from data.roots, so the two go together.
ARGS=(vae_path="$VAE")
if [ "${STAGE:-train}" = eval ]; then ARGS+=(stage=eval 'data.roots=${data.eval_roots}'); fi

if [ "$NUM_GPUS" -ge 2 ]; then
  run accelerate launch --multi_gpu --mixed_precision=no --num_processes "$NUM_GPUS" -m "$MODULE" "${ARGS[@]}" "$@"
else
  run python -m "$MODULE" "${ARGS[@]}" "$@"
fi
