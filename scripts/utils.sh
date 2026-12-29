# Helpers shared by the scripts under scripts/. Each script changes to the repo root and then runs
#   source scripts/utils.sh

# env_setup -- put the repo root (src.*) and the Wan submodule (wan.*) on PYTHONPATH.
env_setup() {
  export PYTHONPATH="$PWD:$PWD/src/external/wan${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1
}

# use_bundled_cuda -- drop the inherited LD_LIBRARY_PATH so torch loads the CUDA / cuDNN it ships. A system
# cuDNN changes the VAE output measurably; the paper results were scored on the bundled libraries.
use_bundled_cuda() { unset LD_LIBRARY_PATH; }

# run <cmd...> -- execute the command; DRY_RUN=1 prints it instead.
run() {
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "$@"
    echo
  else
    "$@"
  fi
}

# need <path> -- exit unless the file or folder exists (not checked under DRY_RUN=1).
need() {
  if [ ! -e "$1" ] && [ "${DRY_RUN:-0}" != 1 ]; then
    echo "missing: $1" >&2
    exit 1
  fi
}

# refuse_existing <file...> -- exit when a result file exists, unless FORCE=1.
refuse_existing() {
  local f
  for f in "$@"; do
    if [ -f "$f" ] && [ "${FORCE:-0}" != 1 ]; then
      echo "refusing to run: $f exists (FORCE=1 overwrites)" >&2
      exit 1
    fi
  done
}

# abs_path <path> -- print the path as an absolute one (for the scripts that change into a submodule).
abs_path() {
  case "$1" in
    /*) echo "$1" ;;
    *) echo "$PWD/$1" ;;
  esac
}

# train_setup <out> [smoke override] -- prologue of the train scripts. Sets
#   OUT     the run folder: env OUT, else <out>; SMOKE=1 appends _smoke
#   RUN     the wandb run name: env RUN, else the last two parts of OUT joined by "_"
#   MODE    empty, or with SMOKE=1 the overrides of a 20-step offline run (plus the given one)
#   RESUME  checkpoint_paths.resume=$OUT/checkpoints/latest.pt when that file exists, else empty
train_setup() {
  env_setup
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
  export OMP_NUM_THREADS=4
  OUT=${OUT:-$1}
  MODE=()
  if [ "${SMOKE:-0}" = 1 ]; then
    OUT="${OUT}_smoke"
    MODE=(train.max_steps=20 ${2:+"$2"} evaluate.every_steps=10 logger.save_steps=20 logger.mode=offline)
  fi
  RUN=${RUN:-$(basename "$(dirname "$OUT")")_$(basename "$OUT")}
  RESUME=()
  if [ -f "$OUT/checkpoints/latest.pt" ]; then
    RESUME=("checkpoint_paths.resume=$OUT/checkpoints/latest.pt")
  fi
}
