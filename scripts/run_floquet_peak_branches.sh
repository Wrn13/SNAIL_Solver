#!/usr/bin/env bash
# One shard of the Floquet branch plots for the leakage peaks (scripts/floquet_peak_branches.py),
# for grid.sh:
#
#   HOSTS="..." scripts/grid.sh launch OUT=results/floquet/floquet_peak_branches_2026-11-02 \
#       PEAKS=results/floquet/floquet_peaks_2026-10-29 scripts/run_floquet_peak_branches.sh
#
# Reads SHARD/NSHARDS from grid.sh. Writes the provenance record first and refuses to
# start without it.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=${OUT:-results/floquet/floquet_peak_branches_2026-11-02}
PEAKS=${PEAKS:-results/floquet/floquet_peaks_2026-10-29}
SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
WORKERS=${WORKERS:-$(( $(nproc --all) - 2 ))}
PY=${PY:-.venv/bin/python}
cmd=("$PY" scripts/floquet_peak_branches.py run "$OUT" "$PEAKS" --leak-min "${LEAK_MIN:-0.1}"
     --shard "$SHARD/$NSHARDS" --workers "$WORKERS")
mkdir -p "$OUT"
PY=$PY scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}" -- "${cmd[@]@Q}" || {
    echo "provenance failed; not running" >&2; exit 1; }
echo "[$(date +%H:%M:%S)] floquet branches on $(hostname) shard $SHARD/$NSHARDS -> $OUT (${WORKERS} workers)"
"${cmd[@]}" > "$OUT/s${SHARD}of${NSHARDS}.log" 2>&1
