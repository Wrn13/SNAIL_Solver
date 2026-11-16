#!/usr/bin/env bash
# One shard of the calibrated bare + chirp run (the 1 MHz wide scan's pass A, via
# scripts/run_1mhz_wide.sh, unchanged) over a pump band given as delta = w_p - w_a/2,
# for grid.sh:
#
#   HOSTS="..." NAME=lowwp scripts/grid.sh launch OUT=results/calibrated/calib_lowwp_2026-11-02 \
#       scripts/run_lowwp_calib.sh
#
# Defaults: w_p = 0.10 .. 0.20 GHz in 1 MHz steps (delta = -1.65 .. -1.55 GHz, 101
# columns), |eta|* = 1.3, 9 coupler levels, pass A only. Writes the provenance record
# first and refuses to start without it.
set -uo pipefail
cd "$(dirname "$0")/.."
export OUT=${OUT:-results/calibrated/calib_lowwp_2026-11-02}
export OFFSETS=${OFFSETS:-'-1.65:-1.55:101'}
export ETA=${ETA:-1.3} LEVELS=${LEVELS:-9} PASSES=${PASSES:-A}
SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
mkdir -p "$OUT"
PY=${PY:-.venv/bin/python} scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}" -- \
    "OUT=$OUT OFFSETS=$OFFSETS ETA=$ETA LEVELS=$LEVELS PASSES=$PASSES SHARD=$SHARD NSHARDS=$NSHARDS scripts/run_1mhz_wide.sh" || {
    echo "provenance failed; not running" >&2; exit 1; }
exec scripts/run_1mhz_wide.sh > "$OUT/s${SHARD}of${NSHARDS}.driver.log" 2>&1
