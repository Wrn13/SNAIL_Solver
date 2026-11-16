#!/usr/bin/env bash
# One shard of replay_levels.py (calibrated 9-level gates re-scored at LEVELS coupler
# levels), for grid.sh:
#
#   HOSTS="..." NAME=rep24 scripts/grid.sh launch OUT=results/calibrated/replay24_1mhz_2026-11-03 \
#       scripts/run_replay_levels.sh
#
# Defaults: the 1 MHz wide scan (results/calibrated/drag_curve_1MHz_2026-10-23, pass A), 1.5-2.0
# GHz every 5 MHz, 24 levels. Writes the provenance record first.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:?set OUT}
SCAN=${SCAN:-results/calibrated/drag_curve_1MHz_2026-10-23}
LEVELS=${LEVELS:-24} LO=${LO:-1.5} HI=${HI:-2.0} STRIDE=${STRIDE:-5}
SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
WORKERS=${WORKERS:-$(( $(nproc --all) - 2 ))}
H=$(ls "$SCAN"/passA_fine/*.h5 | paste -sd,)
mkdir -p "$OUT"
PY=$PY scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}" -- \
    "OUT=$OUT SCAN=$SCAN LEVELS=$LEVELS LO=$LO HI=$HI STRIDE=$STRIDE SHARD=$SHARD NSHARDS=$NSHARDS scripts/run_replay_levels.sh" || {
    echo "provenance failed; not running" >&2; exit 1; }
exec "$PY" scripts/replay_levels.py "$OUT/s${SHARD}of${NSHARDS}.jsonl" "$H" \
    "$SCAN/curves_nodrag_fine.json" --levels "$LEVELS" --lo "$LO" --hi "$HI" \
    --stride "$STRIDE" --shard "$SHARD/$NSHARDS" --workers "$WORKERS" \
    > "$OUT/s${SHARD}of${NSHARDS}.log" 2>&1
