#!/usr/bin/env bash
# Validity check of the ridge-only chirp + tune_up refactor (main 4c7f6f9), 2026-11-18.
#
#   replay/  three columns of calib_kf_eta2_0.900_1.100GHz_2026-11-16 re-run with that
#            run's exact pass-A flags, REPLAYING its stored Rabi tables (steps 2-4 only).
#            The ridge method did not change, so chirp, wp_offset, t_g and 1-F should
#            reproduce the stored columns.
#   fresh/   one column measured from scratch (step 1 included) at reduced resolution
#            (10 coupler levels, 15 rungs, 25 offsets): exercises the gate-only probe.
#
#   scripts/validate_ridge_only.sh            # both, in parallel
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/validation/ridge_only_2026-11-18}
SRC=results/calibrated/calib_kf_eta2_0.900_1.100GHz_2026-11-16
DEV=devices/6Gate4.7SNAIL_kerrfree.json
mkdir -p "$OUT"
scripts/provenance.sh "$OUT" "validate_$(hostname -s)" -- "scripts/validate_ridge_only.sh" \
    || { echo "provenance failed -- not running" >&2; exit 1; }

BASE=(--device "$DEV" --branch above --envelope-m 3 --max-drag-channels 0
      --chirp-max-passes 200 --max-drag-iters 12 --t1-us 50 --t2-us 50
      --drag-decouple-fallback --keep-origin --target-eta 2.0 --residual-cap 1)

# replay: the original pass-A flags (run_1mhz_wide.sh with LEVELS=16 AMP=41 WP_POINTS=41)
"$PY" -m snail_solver.subharmonic_gate_scan "${BASE[@]}" \
    --coupler-levels 16 --amp-points 41 --wp-points 41 --tg-points 9 \
    --offsets=-0.80,-0.75,-0.65 --replay-rabi "$SRC/passA_fine" \
    --column-workers 3 --jobs 6 \
    --outdir "$OUT/replay" --out "$OUT/replay/replay.h5" \
    --log "$OUT/replay/replay.log" --plot "$OUT/replay/replay.png" &
P1=$!

# fresh: step 1 measured, reduced resolution
"$PY" -m snail_solver.subharmonic_gate_scan "${BASE[@]}" \
    --coupler-levels 10 --amp-points 15 --wp-points 25 --tg-points 7 \
    --offsets=-0.75 --column-workers 1 --jobs 24 \
    --outdir "$OUT/fresh" --out "$OUT/fresh/fresh.h5" \
    --log "$OUT/fresh/fresh.log" --plot "$OUT/fresh/fresh.png" &
P2=$!

wait $P1; R1=$?
wait $P2; R2=$?
echo "replay exit $R1, fresh exit $R2"
"$PY" scripts/compare_validation.py "$OUT" "$SRC" | tee "$OUT/summary.md"
echo "done"
