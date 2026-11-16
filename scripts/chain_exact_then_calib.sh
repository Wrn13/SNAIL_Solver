#!/usr/bin/env bash
# Unattended chain (2026-11-04):
#   1. wait for the exact-SNAIL leakage sweeps (grid sessions ex015, ex020), collect them,
#      write the band comparison to results/models/exact_snail_2026-11-04/comparison.txt;
#   2. launch the full drag_curve_1MHz_2026-10-23 calibration (delta = -250..+250 MHz,
#      1 MHz, eta = 1.3, pass A + pass C, then Phase B + figures) with the Kerr-free
#      coupler -- the most accurate model the calibration pipeline can run (the exact
#      potential is QuTiP-only and ~10^3 s per uncalibrated pulse; it agrees with
#      Kerr-free Taylor to ~10% in leakage, see comparison.txt).
#
#   nohup setsid scripts/chain_exact_then_calib.sh > results/chain_2026-11-04.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
PY=.venv/bin/python
H_EX="lcs-akj-05.syr.edu lcs-akj-06 lcs-akj-07.syr.edu lcs-akj-08.syr.edu"
EXO=results/models/exact_snail_2026-11-04
OUT=${OUT:-results/drag_curve_1MHz_kerrfree_2026-11-04}
DEVICE=devices/6Gate4.7SNAIL_kerrfree.json
LEVELS=${LEVELS:-12}

# ---- 1. exact sweeps ---------------------------------------------------------------
for a in 015 020; do
    echo "[$(ts)] waiting for ex$a"
    HOSTS="$H_EX" NAME=ex$a COLLECT=$EXO/alpha$a POLL=300 scripts/grid.sh wait \
        || echo "[$(ts)] ex$a: some shard failed (continuing with what was collected)"
done
$PY scripts/compare_exact_models.py $EXO/comparison.txt
{ echo; echo "## Results ($(ts), scripts/compare_exact_models.py -> comparison.txt)"; echo
  echo '```'; cat $EXO/comparison.txt; echo '```'; } >> $EXO/README.md

# ---- 2. calibration ---------------------------------------------------------------
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}" NAME=kf1mhz COLLECT=$OUT POLL=600
mkdir -p "$OUT"
cat > "$OUT/README.md" <<EOF
# 1 MHz wide calibration at the Kerr-free point (launched $(ts))

Same run as results/calibrated/drag_curve_1MHz_2026-10-23 (scripts/run_1mhz_wide.sh unchanged:
w_p = w_a/2 + delta, delta = -250..+250 MHz in 1 MHz steps, branch above, |eta| = 1.3,
ridge chirp, pass A bare + chirp, pass C chirp + DRAG replaying pass A's chevrons, then
scripts/finalize_5mhz_fine.sh) except for the coupler:

- DEVICE = $DEVICE: g4 = 3.54 MHz, the Kerr-free point of the dressed coupler
  (results/models/kerrfree_2026-11-04). The reference run had g4 = 0, i.e. ~ -51 MHz of Kerr.
- LEVELS = $LEVELS coupler levels (reference: 9, which was truncation-flagged in places).

Model choice: the exact SNAIL potential (snail_solver.exact_coupler) cannot run in the
calibration pipeline (no term expansion / jax engine), and its uncalibrated leakage agrees
with Kerr-free Taylor to ~10% (results/models/exact_snail_2026-11-04/comparison.txt), so the
Kerr-free Taylor coupler is the best model here. Known Kerr-free-specific dead band:
3 w_p ~ w_s + Stark, w_p ~ 1.556-1.590 GHz (delta ~ -194..-160 MHz), where the
harmonic coupler fills (n_c up to ~6) and $LEVELS levels may truncate.

Command, per box (shard i of 4, boxes lcs-akj-05..08):
    OUT=$OUT DEVICE=$DEVICE LEVELS=$LEVELS scripts/run_kerrfree_1mhz.sh
Provenance per shard in provenance/; driver log results/chain_2026-11-04.log.
EOF
echo "[$(ts)] calibration -> $OUT on $HOSTS"
scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
scripts/grid.sh launch "OUT=$OUT DEVICE=$DEVICE LEVELS=$LEVELS scripts/run_kerrfree_1mhz.sh" || exit 1
scripts/grid.sh wait || { echo "[$(ts)] a shard failed; fix and re-launch (cached columns resume)" >&2; exit 1; }
echo "[$(ts)] Phase B + figures -> $OUT/figs_fine"
OUT=$OUT DEVICE=$DEVICE WORKERS=$(nproc --all) scripts/finalize_5mhz_fine.sh > "$OUT/finalize.log" 2>&1
tail -5 "$OUT/finalize.log"
echo "[$(ts)] finished"
