#!/usr/bin/env bash
# Second half of the 2026-11-12 results/ reorganization: moves g4_scan/kf_g4_scan_eta2_2026-11-10,
# g4_scan/kf_g4_scan_tq_eta2_2026-11-12 and grid_logs (-> logs/grid) once nothing writes them:
# waits for WAIT_PIDS (the drivers) and for no kfg4* tmux session on this box or 05/07/08.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 600; done
done
while :; do
    n=$(tmux ls 2> /dev/null | grep -c '^kfg4')
    for h in lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu; do
        n=$((n + $(ssh "$h" "tmux ls 2> /dev/null | grep -c '^kfg4'" 2> /dev/null || echo 0)))
    done
    [[ $n == 0 ]] && break
    echo "[$(ts)] $n kfg4 tmux sessions still open"; sleep 600
done
.venv/bin/python scripts/reorganize_results.py --only kf_g4_scan_eta2_2026-11-10,kf_g4_scan_tq_eta2_2026-11-12,grid_logs
.venv/bin/python scripts/reorganize_results.py --rewrite-only --only kf_g4_scan_eta2_2026-11-10,kf_g4_scan_tq_eta2_2026-11-12,grid_logs
echo "[$(ts)] done"
