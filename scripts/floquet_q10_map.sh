#!/usr/bin/env bash
# Floquet branch map of the 1 MHz-wide scan's device at 10 TRANSMON levels (12 coupler
# levels, the converged reference), the 10 MHz grid of floquet/levels12. Runs ON
# lcs-akj-08: one GPU propagator process per MIG slice (detunings sharded over them)
# and one CPU pool tracking each detuning as its propagators land.
#
#   scripts/floquet_q10_map.sh            launch (nohup; logs in OUT/logs)
#
# Output: OUT/q10_levels12/levels12/d<delta>.npz (floquet_branch_map.py format + columns)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/calibrated/drag_curve_1MHz_2026-10-23/floquet
Q=${Q:-10}; L=${L:-12}; DELTAS=${DELTAS:--250:250:51}; WORKERS=${WORKERS:-60}
ROOT=$OUT/q${Q}_levels$L
mkdir -p "$ROOT/logs"
ARGS="--qubit-levels $Q --levels $L --deltas=$DELTAS"
scripts/provenance.sh "$ROOT" "q${Q}_levels${L}_$(hostname -s)" -- \
    scripts/floquet_q10_map.sh "Q=$Q L=$L DELTAS=$DELTAS" || { echo "provenance failed"; exit 1; }
mapfile -t MIGS < <(nvidia-smi -L | sed -n 's/.*(UUID: \(MIG-[^)]*\)).*/\1/p')
N=${#MIGS[@]}
(( N > 0 )) || { echo "no MIG slices found"; exit 1; }
for i in "${!MIGS[@]}"; do
    CUDA_VISIBLE_DEVICES=${MIGS[$i]} XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 \
        nohup .venv/bin/python scripts/floquet_branch_map_gpu.py props "$OUT" $ARGS \
        --shard "$i/$N" > "$ROOT/logs/props_$i.log" 2>&1 &
done
CUDA_VISIBLE_DEVICES= nohup .venv/bin/python scripts/floquet_branch_map_gpu.py track "$OUT" $ARGS \
    --workers "$WORKERS" > "$ROOT/logs/track.log" 2>&1 &
echo "launched $N props shards + tracker ($WORKERS workers) -> $ROOT"
