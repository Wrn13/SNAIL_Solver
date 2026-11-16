#!/usr/bin/env bash
# One shard of the uncalibrated leakage sweep (scripts/leak_sweep.py), for grid.sh:
#
#   HOSTS="..." scripts/grid.sh launch OUT=results/leak_sweeps/leak_sweep_2026-10-29 scripts/run_leak_sweep.sh
#
# Reads SHARD/NSHARDS from grid.sh. Writes the provenance record first and refuses to
# start without it.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=${OUT:-results/leak_sweeps/leak_sweep_2026-10-29}
SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
WORKERS=${WORKERS:-$(( $(nproc --all) - 2 ))}
PY=${PY:-.venv/bin/python}
cmd=("$PY" scripts/leak_sweep.py "$OUT" --wp "${WP:-0.010:2.500:0.001}"
     --etas "${ETAS:-1,1.4,1.8,2.2,2.6}" --levels "${LEVELS:-9}" --shard "$SHARD/$NSHARDS" --workers "$WORKERS")
PY=$PY scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}" -- "${cmd[@]@Q}" || {
    echo "provenance failed; not running" >&2; exit 1; }
echo "[$(date +%H:%M:%S)] leak sweep on $(hostname) shard $SHARD/$NSHARDS -> $OUT (${WORKERS} workers)"
"${cmd[@]}" > "$OUT/s${SHARD}of${NSHARDS}.log" 2>&1
