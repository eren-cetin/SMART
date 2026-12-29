#!/usr/bin/env bash
# FLOPs of the rows of the Minecraft generation table (src/flops/mc_rows.py), cumulative at the end of the
# bands 1-64 / 65-256 / 257-768 / 769-1792. The real rollouts are traced on one episode (256 context frames,
# frames [256, 2048) generated): every DiT denoise call is measured at one step and multiplied by 50. FLOPs
# depend on shapes only, so one episode is the measurement. One GPU, about 25 minutes.
#
#   bash scripts/flops/minecraft.sh                         # SMART row
#   METHOD=millivid bash scripts/flops/minecraft.sh
#
# METHOD and the table's PFLOPs per band:
#   smart      (default) 0.91 / 3.46 / 10.2 / 23.8 with the memory carried incrementally (printed as
#              `roller`), beside `rebuild`, the rollout as scored (memory rebuilt every chunk:
#              0.95 / 3.75 / 11.7 / 30.2)
#   full_res   Causal (7F), 0.72 / 2.62 / 7.77 / 18.1
#   framepack  FramePack, 1.71 / 6.62 / 19.7 / 45.9
#   millivid   MilliVid, 2.40 / 8.95 / 26.2 / 65.5
# One "generation" pass measures the VAE, SMART as scored and the three baselines together; METHOD picks the
# row printed at the end, and smart adds the incremental-memory pass. A pass whose JSON exists is not traced again.
#
# Output: $OUT/{mc_generation,mc_roller}.json and the printed table (+VAE columns are the table cells).
#
# Env: METHOD (above), DATA (2048-frame test set, default data/loopcraft/eval/2048x256x256),
#      CKPT (the Minecraft DiT, default checkpoints/minecraft/dit.pt; <run>/checkpoints/<name>.pt for a training
#      run), OUT (default outputs/pflops/minecraft), FORCE=1 (trace again).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/utils.sh
env_setup
use_bundled_cuda

METHOD=${METHOD:-smart}
DATA=${DATA:-data/loopcraft/eval/2048x256x256}
CKPT=${CKPT:-checkpoints/minecraft/dit.pt}
OUT=${OUT:-outputs/pflops/minecraft}
GEN="$OUT/mc_generation.json"
ROL="$OUT/mc_roller.json"
need "$DATA"
need "$CKPT"

if [ ! -f "$GEN" ] || [ "${FORCE:-0}" = 1 ]; then
  run python -m src.flops.mc_rows generation --data "$DATA" --ckpt "$CKPT" --out "$OUT"
fi
if [ "$METHOD" = smart ] && { [ ! -f "$ROL" ] || [ "${FORCE:-0}" = 1 ]; }; then
  run python -m src.flops.mc_rows roller --data "$DATA" --ckpt "$CKPT" --out "$OUT"
fi

# The table cell of a band = model FLOPs up to the band's last frame + VAE (encode of the 256 context frames +
# decode of the frames generated so far).
run python - "$METHOD" "$GEN" "$ROL" <<'EOF'
import json
import sys

method, gen_path, rol_path = sys.argv[1:4]
gen = json.load(open(gen_path))
vae, cum_dec = gen["vae"], 0.0
rows = {"model": gen[method]["bands"]}
if method == "smart":
    rows = {"roller (table)": json.load(open(rol_path))["bands"], "rebuild (as scored)": rows["model"]}
print("band\t" + "\t".join(f"{name}\t+VAE" for name in rows) + "\t(PFLOPs, cumulative; +VAE is the table cell)")
for band, dec in vae["decode_per_band"].items():
    cum_dec += dec
    cells = [f"{r[band]['cumulative'] / 1e15:.3f}\t{(r[band]['cumulative'] + vae['context_encode'] + cum_dec) / 1e15:.3f}" for r in rows.values()]
    print(band + "\t" + "\t".join(cells))
EOF
