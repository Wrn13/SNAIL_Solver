#!/usr/bin/env bash
# The 1-3 and 1-2 g4 maps with q2 at 5.360 GHz (user decision 2026-12-06: q2 in the good
# high-w_p plateau of the 2-qubit TQ map; w_p 1.86 = middle of the 1.85-1.88 window where the
# uncalibrated 1-2 gate is good (leak < 1e-2, T > 0.9) for 11-12 of 12 g4 values in 3.0-4.0;
# at g4 3.54: leak 2.5e-4, T 0.926). Same grids and solvers as scripts/q2_3p872_sweeps.sh:
#   q13 A -> q12 A -> q13 B -> q12 B
#   GPU_EXCLUDE=lcs-akj-08.syr.edu nohup setsid scripts/q2_5p360_sweeps.sh > results/logs/q2_5p360_sweeps.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
O13=results/three_qubit/q13_g4_sweep_q2_5p360_2026-12-06
O12=results/three_qubit/q12_g4_sweep_q2_5p360_2026-12-06
for ST in A B; do
    echo "[$(date '+%F %T')] q13 stage $ST"
    Q2=5.360 STAGES=$ST OUT=$O13 scripts/q13_g4_sweep.sh >> results/logs/q13_g4_sweep_q2_5p360.log 2>&1
    echo "[$(date '+%F %T')] q12 stage $ST"
    WP=1.86 STAGES=$ST OUT=$O12 scripts/q12_g4_sweep.sh >> results/logs/q12_g4_sweep_q2_5p360.log 2>&1
done
echo "[$(date '+%F %T')] done"
