#!/usr/bin/env bash
# One shard of a calibrated bare + chirp run in which EVERY column chirps along its
# measured ridge, for grid.sh:
#
#   HOSTS="..." NAME=wp46 scripts/grid.sh launch OUT=results/calibrated/calib_wp0p4_0p6_2026-11-03 \
#       OFFSETS='-1.35:-1.15:201' scripts/run_calib_ridge.sh
#
# Pass A of scripts/run_1mhz_wide.sh (same flags, --max-drag-channels 0), plus
# --chirp-free-max-frac 0: a ridge swing below 10% of a half-linewidth is chirped
# rather than dropped (no_measurable_shift), so the chirp trace never silently equals
# the bare one. Railed or unusable ridges stay chirp-free (exclusions). This is what
# results/calibrated/calib_lowwp_2026-11-02 needed a replay (run_lowwp_ridge_chirp.sh) to get.
# OFFSETS are delta = w_p - w_a/2 (GHz). Writes the provenance record first.
# Output: $OUT/passA_ridge/ ; score with curve_drag_vs_bare.py, plot with
# plot_chirp_vs_bare.py.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

PY=${PY:-.venv/bin/python}
OUT=${OUT:?set OUT}
OFFSETS=${OFFSETS:?set OFFSETS (delta = w_p - w_a/2, GHz; lo:hi:n or comma list)}
LEVELS=${LEVELS:-9} ETA=${ETA:-1.3} JOBS=${JOBS:-6}
SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
WORKERS=${WORKERS:-$(( $(nproc --all) / JOBS ))}
DIR="$OUT/passA_ridge"
TAG="eta$(printf '%g' "$ETA" | tr '.' 'p')_ridge_s${SHARD}of${NSHARDS}"
mkdir -p "$DIR"
if [ -f "$DIR/$TAG.done" ]; then echo "skip $DIR/$TAG (already finished)"; exit 0; fi
PY=$PY scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}" -- \
    "OUT=$OUT OFFSETS=$OFFSETS ETA=$ETA LEVELS=$LEVELS SHARD=$SHARD NSHARDS=$NSHARDS scripts/run_calib_ridge.sh" || {
    echo "provenance failed; not running" >&2; exit 1; }
"$PY" -m snail_solver.subharmonic_gate_scan \
    --device 6Gate4.7SNAIL.json --branch above --probe-shape gate \
    --coupler-levels "$LEVELS" --amp-points 41 --wp-points 41 --tg-points 9 \
    --chirp-max-passes 200 --max-drag-iters 12 --t1-us 50 --t2-us 50 \
    --chirp-free-fallback --drag-decouple-fallback \
    --keep-origin --target-eta "$ETA" --chirp-source ridge --residual-cap 1 \
    --shard "$SHARD/$NSHARDS" --column-workers "$WORKERS" --jobs "$JOBS" \
    --max-drag-channels 0 --envelope-m 3 --chirp-free-max-frac 0 \
    --offsets="$OFFSETS" --outdir "$DIR" --out "$DIR/$TAG.h5" \
    --log "$DIR/$TAG.log" --plot "$DIR/$TAG.png" > "$OUT/s${SHARD}of${NSHARDS}.driver.log" 2>&1 \
    && touch "$DIR/$TAG.done"
