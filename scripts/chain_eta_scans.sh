#!/usr/bin/env bash
# Unattended chain (2026-11-05), run with the Kerr-free calibration paused:
#   1. Kerr-free Taylor (g4 = 3.54 MHz) uncalibrated leakage sweep over the FULL range
#      w_p = 10 MHz..2.5 GHz at 1 MHz, |eta| = 1, 1.3, 1.8, 2.2, 2.6 (1.1, 1.2, 1.4
#      dropped at the user's request, 2026-11-05 13:52) --
#      the same grid as the g4 = 0 sweeps (leak_sweep_24lvl_2026-10-29, _eta1p1_1p2_,
#      _eta1p3_), 24 coupler levels;
#   (the exact-SNAIL scan at |eta| = 1.1, 1.2, 1.4 is cancelled, same request)
#   and stops. The paused calibration (results/drag_curve_1MHz_kerrfree_2026-11-04) is
#   NOT re-launched: the user reviews the eta scans first. Resume it by hand with the
#   launch/wait/finalize block of scripts/chain_exact_then_calib.sh (cached columns skip).
#
#   nohup setsid scripts/chain_eta_scans.sh > results/chain_2026-11-05.log 2>&1 &
#   SKIP_KF_LAUNCH=1 ...  when the kfeta shards are already running (just wait for them)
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
NC=$(nproc --all)
KF=results/leak_sweeps/kerrfree_eta_2026-11-05
EX=results/exact_snail_eta_2026-11-05
BANDS=0.40:0.50:0.002,1.19:1.34:0.002,1.50:1.75:0.002,1.80:1.95:0.002

scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
# grid.sh sync skips results/: push the device files (and READMEs) the sweeps read
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$KF" "$EX" "$h:$PWD/" || exit 1
done

# ---- 1. Kerr-free Taylor, full eta scan --------------------------------------------
echo "[$(ts)] Kerr-free eta scan -> $KF"
[[ -n ${SKIP_KF_LAUNCH:-} ]] || NAME=kfeta COLLECT=$KF scripts/grid.sh launch OUT=$KF LEAK_DEVICE=$KF/device.json \
    WP=0.010:2.500:0.001 ETAS=1,1.3,1.8,2.2,2.6 LEVELS=24 \
    scripts/run_leak_sweep.sh || exit 1
NAME=kfeta COLLECT=$KF POLL=600 scripts/grid.sh wait \
    || echo "[$(ts)] kfeta: some shard failed (continuing)"

echo "[$(ts)] eta scans done"

echo "[$(ts)] calibration NOT resumed (waiting for review)"
