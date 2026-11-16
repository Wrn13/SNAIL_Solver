#!/usr/bin/env bash
# Floquet annotation of the Kerr-free eta scan (2026-11-06), the Kerr-free counterpart of
# floquet_wide_2026-10-28 + floquet_peaks_2026-10-29 (which annotate the g4 = 0 sweeps):
#   1. wide Floquet map, Kerr-free device, 9 levels, w_p 10 MHz..2.5 GHz at 2 MHz,
#      |eta| <= 2.6 (same eta spacing as the g4 = 0 map) -> coupler k w_p ~ n w_s bands
#   2. Floquet follow-up of the 259 Kerr-free peaks (all 5 eta), 24 levels -> process labels
# The paused calibration is NOT resumed.
#
#   nohup setsid scripts/chain_kf_floquet.sh > results/logs/chain_2026-11-06.log 2>&1 &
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
W=results/floquet/floquet_wide_kerrfree_2026-11-06
K=results/floquet/floquet_peaks_kerrfree_2026-11-06
SRC=results/leak_sweeps/kerrfree_eta_2026-11-05

scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$W" "$K" "$SRC/device.json" "$h:$PWD/" || exit 1
done

echo "[$(ts)] 1. Kerr-free wide Floquet map -> $W"
NAME=kfwide COLLECT=$W scripts/grid.sh launch OUT=$W ETA_MAX=2.6 N_ETA=348 \
    scripts/run_floquet_wide.sh || exit 1
NAME=kfwide COLLECT=$W POLL=120 scripts/grid.sh wait || echo "[$(ts)] kfwide: some shard failed"

echo "[$(ts)] 2. Kerr-free Floquet peaks -> $K"
NAME=kfpk COLLECT=$K scripts/grid.sh launch OUT=$K PEAKS=$K/peaks.csv \
    LEAK_DEVICE=$SRC/device.json LEVELS=24 scripts/run_floquet_peaks.sh || exit 1
NAME=kfpk COLLECT=$K POLL=120 scripts/grid.sh wait || echo "[$(ts)] kfpk: some shard failed"

echo "[$(ts)] done; calibration NOT resumed"
