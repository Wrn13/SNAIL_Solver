#!/usr/bin/env bash
# Kerr-free calibration at |eta| = 2.0, 16 coupler levels (2026-11-06): a 5 MHz grid over
# delta = -250..+250 MHz (w_p = 1.75 + delta) plus 1 MHz columns around the leakage peaks,
# with an early-stop gate. scripts/run_kerrfree_1mhz.sh -> run_1mhz_wide.sh unchanged, env
# overrides only (DEVICE, LEVELS=16, ETA=2.0, OFFSETS, PASSES, WORKERS/JOBS).
#
#   0. wait for the Kerr-free Floquet chain (chain_kf_floquet.sh) to free the boxes
#   1. hi        5 MHz, delta 0..+250 (w_p 1.75-2.00, the uncalibrated plateau), pass A
#   2. GATE      scripts/calib_gate_check.py on hi/passA_fine -- STOP if too poor
#                (thresholds GATE_ARGS; verdict in hi/gate_passA_fine.json)
#   3. hi        pass C (chirp + DRAG, replays pass A's chevrons)
#   4. peaks_hi  1 MHz around the peaks at w_p >= 1.75 (99 columns), pass A + C
#   5. lo        5 MHz, delta -250..-5 (w_p 1.50-1.745), pass A + C
#   6. peaks_lo  1 MHz around the peaks at w_p < 1.75 (52 columns), pass A + C
#   7. finalize_5mhz_fine.sh on every part
# Peak columns: +-5 MHz around every Kerr-free uncalibrated leakage peak at |eta| = 1.8 and
# 2.2 (results/floquet/floquet_peaks_kerrfree_2026-11-06/peaks.csv; |eta| = 2.0 peaks lie between,
# Stark-shifted), windows < 5 MHz apart joined, the 1.55-1.63 heating band and features
# wider than 30 MHz left to the 5 MHz grid, 5 MHz-grid points dropped (already in hi/lo):
# R/peaks_{hi,lo}_offsets.txt. Separate OUT dirs because run_1mhz_wide.sh's per-shard .done
# sentinel and .h5 are named by eta and shard only. All column names sit on the 1 MHz grid,
# so a later full 1 MHz refinement (scripts/kf_eta2_refine_1mhz.sh) reuses every column.
# Stop at any time: NAME=kfe2 scripts/grid.sh stop, then kill this script.
#
#   nohup setsid scripts/chain_kf_eta2_calib.sh > results/logs/chain_kf_eta2_calib.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
DEV=devices/6Gate4.7SNAIL_kerrfree.json
GATE_ARGS=${GATE_ARGS:-}
COMMON=(DEVICE=$DEV LEVELS=16 ETA=2.0)

run() {                                   # run OUTDIR OFFSETS PASSES WORKERS JOBS
    local out=$1 off=$2 passes=$3 w=$4 j=$5
    echo "[$(ts)] launch $out passes=$passes workers=${w}x$j offsets=${off:0:60}..."
    NAME=kfe2 COLLECT=$out scripts/grid.sh launch OUT=$out OFFSETS=$off PASSES="$passes" \
        WORKERS=$w JOBS=$j "${COMMON[@]}" scripts/run_kerrfree_1mhz.sh || return 1
    NAME=kfe2 COLLECT=$out POLL=600 scripts/grid.sh wait
}

while pgrep -f chain_kf_floquet.sh >/dev/null; do sleep 300; done
echo "[$(ts)] boxes free"
mkdir -p "$R/hi" "$R/lo" "$R/peaks_hi" "$R/peaks_lo"
PK_HI=$(cat "$R/peaks_hi_offsets.txt")
PK_LO=$(cat "$R/peaks_lo_offsets.txt")
scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1

# columns per shard -> workers x jobs (<= 70 cores) so each pass is one or two batches
run "$R/hi" 0:0.25:51 A 13 5 || echo "[$(ts)] hi pass A: some shard failed"
if ! .venv/bin/python scripts/calib_gate_check.py "$R/hi/passA_fine" $GATE_ARGS; then
    echo "[$(ts)] GATE: STOP -- calibration too poor; nothing further launched"
    exit 0
fi
echo "[$(ts)] GATE: PASS"
run "$R/hi" 0:0.25:51 C 13 5          || echo "[$(ts)] hi pass C: some shard failed"
run "$R/peaks_hi" "$PK_HI" "A C" 13 5 || echo "[$(ts)] peaks_hi: some shard failed"
run "$R/lo" -0.25:-0.005:50 "A C" 13 5 || echo "[$(ts)] lo: some shard failed"
run "$R/peaks_lo" "$PK_LO" "A C" 13 5 || echo "[$(ts)] peaks_lo: some shard failed"
for o in hi peaks_hi lo peaks_lo; do
    OUT=$R/$o DEVICE=$DEV scripts/finalize_5mhz_fine.sh || echo "[$(ts)] finalize $o failed"
done
for o in hi peaks_hi lo peaks_lo; do
    .venv/bin/python scripts/calib_gate_check.py "$R/$o/passC_fine" $GATE_ARGS
done
echo "[$(ts)] done"
