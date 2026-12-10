#!/usr/bin/env bash
# The 1-3 and 1-2 g4 maps with q2 moved to 3.872 GHz (user decision 2026-12-02: the 1-2 pump of
# 0.3 GHz sat on a leakage fringe of the 2-qubit map, 0.372 GHz is in a good window). Order: both
# coarse stages first, then both fine stages:
#   q13 A -> q12 A -> q13 B -> q12 B
#   GPU_EXCLUDE=lcs-akj-08.syr.edu nohup setsid scripts/q2_3p872_sweeps.sh > results/logs/q2_3p872_sweeps.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
O13=results/three_qubit/q13_g4_sweep_q2_3p872_2026-12-02
O12=results/three_qubit/q12_g4_sweep_q2_3p872_2026-12-02
for ST in A B; do
    echo "[$(date '+%F %T')] q13 stage $ST"
    Q2=3.872 STAGES=$ST OUT=$O13 scripts/q13_g4_sweep.sh >> results/logs/q13_g4_sweep_q2_3p872.log 2>&1
    echo "[$(date '+%F %T')] q12 stage $ST"
    WP=0.372 STAGES=$ST OUT=$O12 scripts/q12_g4_sweep.sh >> results/logs/q12_g4_sweep_q2_3p872.log 2>&1
done
echo "[$(date '+%F %T')] done"
