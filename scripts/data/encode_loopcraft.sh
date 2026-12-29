#!/usr/bin/env bash
# Encode the raw LoopCraft shards into the latent shards the Minecraft memory and DiT train on
# (configs/data_prep/encode_loopcraft.yaml): frames 0-600 of every episode through MilliVid's image
# autoencoder at the native 256x256, one latent frame per pixel frame. Input and output folders are the ones
# the config names; the train set is about 1.9 TB.
#
#   NUM_GPUS=8 bash scripts/data/encode_loopcraft.sh                                  # train split
#   STAGE=eval EVAL_ROOT=<raw test shards> bash scripts/data/encode_loopcraft.sh      # eval scenes
#   bash scripts/data/encode_loopcraft.sh max_scenes=8                                # smoke
#
# The eval scenes of the paper runs are two raw shards of the LoopCraft test split.
# Encoding into a populated folder appends: a process counts the samples already there and skips that many.
# Delete the folder first for a fresh encode.
#
# Env: NUM_GPUS (default 1), STAGE (train | eval), EVAL_ROOT (folder of raw shards, required for STAGE=eval).
# Extra arguments go to Hydra.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup
export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=4

NUM_GPUS=${NUM_GPUS:-1}
MODULE=src.data.preprocess.encode_dataset.generate_encoded_dataset

# stage names the output subfolder only; the input always comes from data.roots, so the two go together.
ARGS=(--config-name=data_prep/encode_loopcraft)
if [ "${STAGE:-train}" = eval ]; then
  ARGS+=(stage=eval "data.roots=[$(abs_path "${EVAL_ROOT:?set EVAL_ROOT to the raw test shards}")]")
fi

if [ "$NUM_GPUS" -ge 2 ]; then
  run accelerate launch --multi_gpu --mixed_precision=no --num_processes "$NUM_GPUS" -m "$MODULE" "${ARGS[@]}" "$@"
else
  run python -m "$MODULE" "${ARGS[@]}" "$@"
fi
