#!/usr/bin/env bash
# One shard of the wide-band Floquet map (scripts/floquet_wide_map.py), for grid.sh:
#
#   HOSTS="..." scripts/grid.sh launch OUT=results/floquet/floquet_wide_kerrfree_2026-11-06 \
#       ETA_MAX=2.6 N_ETA=348 scripts/run_floquet_wide.sh
#
# The device is OUT/device.json ({"device", "branch"}), which must already be there.
# Reads SHARD/NSHARDS from grid.sh. Writes the provenance record first and refuses to
# start without it.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=${OUT:?set OUT}
[[ -f $OUT/device.json ]] || { echo "no $OUT/device.json; not running" >&2; exit 1; }
SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
WORKERS=${WORKERS:-$(( $(nproc --all) - 2 ))}
PY=${PY:-.venv/bin/python}
cmd=("$PY" scripts/floquet_wide_map.py "$OUT" --wp "${WP:-0.010:2.500:0.002}"
     --levels "${LEVELS:-9}" --eta-max "${ETA_MAX:-2.2}" --n-eta "${N_ETA:-294}"
     --shard "$SHARD/$NSHARDS" --workers "$WORKERS")
PY=$PY scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}" -- "${cmd[@]@Q}" || {
    echo "provenance failed; not running" >&2; exit 1; }
echo "[$(date +%H:%M:%S)] floquet wide map on $(hostname) shard $SHARD/$NSHARDS -> $OUT (${WORKERS} workers)"
"${cmd[@]}" > "$OUT/map_s${SHARD}of${NSHARDS}.log" 2>&1
