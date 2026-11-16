#!/usr/bin/env bash
# Re-calibrate the low-w_p run's chirp-free columns WITH the measured ridge chirp.
#
#   scripts/run_lowwp_ridge_chirp.sh            (one box; ~1 h for 46 columns)
#
# results/calibrated/calib_lowwp_2026-11-02 pass A left 46/101 columns chirp-free
# (no_measurable_shift): their ridge swings 0.01-0.45 MHz at eta*, under the default
# --chirp-free-max-frac 0.10 of a half-linewidth, so the chirp was dropped. Here the
# same pass A (flags as scripts/run_1mhz_wide.sh) REPLAYS each column's stored step-1
# chevrons (--replay-rabi; nothing re-measured) with --chirp-free-max-frac 0, so
# every column with a usable ridge chirps along it. Steps 2-4 (chirp, residual,
# length) are redone. Output: $OUT/passA_ridge/ ; score with curve_drag_vs_bare.py.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/calibrated/calib_lowwp_2026-11-02}
OFFSETS=${OFFSETS:?set OFFSETS to the chirp-free deltas (comma list, GHz)}
LEVELS=${LEVELS:-9} ETA=${ETA:-1.3} JOBS=${JOBS:-6}
WORKERS=${WORKERS:-$(( $(nproc --all) / JOBS ))}
DIR="$OUT/passA_ridge"
TAG="eta$(printf '%g' "$ETA" | tr '.' 'p')_ridge"
mkdir -p "$DIR"
PY=$PY scripts/provenance.sh "$OUT" ridge -- \
    "OUT=$OUT OFFSETS=$OFFSETS ETA=$ETA LEVELS=$LEVELS scripts/run_lowwp_ridge_chirp.sh" || {
    echo "provenance failed; not running" >&2; exit 1; }
"$PY" -m snail_solver.subharmonic_gate_scan \
    --device 6Gate4.7SNAIL.json --branch above --probe-shape gate \
    --coupler-levels "$LEVELS" --amp-points 41 --wp-points 41 --tg-points 9 \
    --chirp-max-passes 200 --max-drag-iters 12 --t1-us 50 --t2-us 50 \
    --chirp-free-fallback --drag-decouple-fallback \
    --keep-origin --target-eta "$ETA" --chirp-source ridge --residual-cap 1 \
    --column-workers "$WORKERS" --jobs "$JOBS" \
    --max-drag-channels 0 --envelope-m 3 \
    --replay-rabi "$OUT/passA_fine" --chirp-free-max-frac 0 \
    --offsets="$OFFSETS" --outdir "$DIR" --out "$DIR/$TAG.h5" \
    --log "$DIR/$TAG.log" --plot "$DIR/$TAG.png" && touch "$DIR/$TAG.done"
