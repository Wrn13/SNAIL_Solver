#!/usr/bin/env bash
# Calibrated gates of the Kerr-free |eta| = 2.0, 16-level device over a new pump window
# (2026-11-16, user request: "try calibrating gates in the .9-1.1 GHz region"). Same pipeline
# and settings as results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06 (ridge chirp,
# pass A bare + chirp; pass C DRAG only if PASSES includes C), via run_kerrfree_1mhz.sh.
#
#   LO=-0.85 HI=-0.65 STEP=0.005 PASSES=A scripts/kf_eta2_calib_window.sh   # w_p = 1.75 + delta
#   run detached: nohup setsid env LO=.. HI=.. scripts/kf_eta2_calib_window.sh > LOG 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
LO=${LO:?set LO (GHz)} HI=${HI:?set HI (GHz)} STEP=${STEP:-0.005} PASSES=${PASSES:-A}
N=$(.venv/bin/python -c "print(int(round(($HI - ($LO)) / $STEP)) + 1)")
WLO=$(.venv/bin/python -c "print(f'{1.75 + $LO:.3f}')") WHI=$(.venv/bin/python -c "print(f'{1.75 + $HI:.3f}')")
OUT=${OUT:-results/calibrated/calib_kf_eta2_${WLO}_${WHI}GHz_2026-11-16}
DEV=devices/6Gate4.7SNAIL_kerrfree.json
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"
mkdir -p "$OUT"
cat > "$OUT/README.md" <<EOR
# Calibrated gates, Kerr-free |eta| = 2.0, 16 levels: w_p $WLO..$WHI GHz ($N columns, step $STEP GHz)

User request 2026-11-16: does calibration recover the fidelity in the 0.9-1.1 GHz window, where
the uncalibrated gate leaks little but transfers poorly (A <-> coupler conversion Stark shift,
results/g4_scan/kf_g4_scan_eta2_2026-11-10/figs/g4_leak_harmonics.png)?

Same pipeline and physics settings as results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
(device $DEV, g4 = 3.54 MHz, |eta| = 2.0, 16 coupler levels, ridge chirp), passes: $PASSES.
Launched $(ts) by scripts/kf_eta2_calib_window.sh (LO=$LO HI=$HI STEP=$STEP PASSES="$PASSES");
per-shard provenance in provenance/. Results: passA_fine/, curves_nodrag_fine.json after finalize.
EOR
echo "[$(ts)] $OUT: delta $LO..$HI GHz step $STEP, $N columns, passes $PASSES"
scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=kfe2w COLLECT=$OUT scripts/grid.sh launch OUT=$OUT OFFSETS=$LO:$HI:$N PASSES="$PASSES" \
    DEVICE=$DEV LEVELS=16 ETA=2.0 scripts/run_kerrfree_1mhz.sh || exit 1
NAME=kfe2w COLLECT=$OUT POLL=600 scripts/grid.sh wait
OUT=$OUT DEVICE=$DEV scripts/finalize_5mhz_fine.sh
echo "[$(ts)] done"
