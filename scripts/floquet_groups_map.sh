#!/usr/bin/env bash
# Floquet branches with every branch's population grouped by transmon state, at the four
# marked spikes of infidelity_vs_detuning (delta = -240, -170, -70, +200 MHz), 10 transmon
# levels x 12 coupler levels. Runs ON lcs-akj-08: one GPU propagator process per detuning
# (floquet_branch_map_gpu.py props, one MIG slice each), then floquet_groups_map.py track.
#
#   scripts/floquet_groups_map.sh        launch (nohup; logs in ROOT/logs)
#   L=24 DELTAS=200 ETA_PARTS=7 scripts/floquet_groups_map.sh
#        one detuning, its |eta| grid split over ETA_PARTS MIG slices (large dims)
#
# Output: OUT/q10_levels12/levels12/d<delta>.npz (see floquet_groups_map.py)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/calibrated/drag_curve_1MHz_2026-10-23/floquet/groups
Q=${Q:-10}; L=${L:-12}; DELTAS=${DELTAS:--240,-170,-70,200}; ETA_PARTS=${ETA_PARTS:-1}
ROOT=$OUT/q${Q}_levels$L
mkdir -p "$ROOT/logs"
ARGS="--qubit-levels $Q --levels $L --deltas=$DELTAS"
scripts/provenance.sh "$ROOT" "q${Q}_groups_$(hostname -s)" -- \
    scripts/floquet_groups_map.sh "Q=$Q L=$L DELTAS=$DELTAS ETA_PARTS=$ETA_PARTS" \
    || { echo "provenance failed"; exit 1; }
mapfile -t MIGS < <(nvidia-smi -L | sed -n 's/.*(UUID: \(MIG-[^)]*\)).*/\1/p')
if (( ETA_PARTS > 1 )); then
    (( ${#MIGS[@]} >= ETA_PARTS )) || { echo "need $ETA_PARTS MIG slices, found ${#MIGS[@]}"; exit 1; }
    for i in $(seq 0 $((ETA_PARTS - 1))); do
        CUDA_VISIBLE_DEVICES=${MIGS[$i]} XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 \
            nohup .venv/bin/python scripts/floquet_groups_map.py props "$OUT" $ARGS \
            --eta-shard "$i/$ETA_PARTS" > "$ROOT/logs/props_$i.log" 2>&1 &
    done
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nohup .venv/bin/python scripts/floquet_groups_map.py track \
        "$OUT" $ARGS --eta-parts "$ETA_PARTS" > "$ROOT/logs/track.log" 2>&1 &
    echo "launched $ETA_PARTS |eta|-shard props + tracker -> $ROOT"
    exit 0
fi
IFS=, read -ra DS <<< "$DELTAS"
N=${#DS[@]}
(( ${#MIGS[@]} >= N )) || { echo "need $N MIG slices, found ${#MIGS[@]}"; exit 1; }
for i in $(seq 0 $((N - 1))); do
    CUDA_VISIBLE_DEVICES=${MIGS[$i]} XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 \
        nohup .venv/bin/python scripts/floquet_branch_map_gpu.py props "$OUT" $ARGS \
        --shard "$i/$N" > "$ROOT/logs/props_$i.log" 2>&1 &
done
CUDA_VISIBLE_DEVICES= nohup .venv/bin/python scripts/floquet_groups_map.py track "$OUT" $ARGS \
    > "$ROOT/logs/track.log" 2>&1 &
echo "launched $N props + tracker -> $ROOT"
