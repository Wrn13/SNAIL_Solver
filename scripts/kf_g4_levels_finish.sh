#!/usr/bin/env bash
# Finishes the coupler-truncation check after its driver (kf_g4_levels_gpu.sh) was stopped on
# 2026-11-12 to cancel the 32-level stage (user request: every overheated point is a bad gate).
# Waits for the 24-level GPU jobs (tmux kfg4lv_L24_*), collects their rows and runs the
# comparison (scripts/compare_kf_g4_levels.py; there is no L32 data).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
C=$OUT/levels_check
hosts=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)
while :; do
    left=$(tmux ls 2> /dev/null | grep -c '^kfg4lv_L24')
    for h in "${hosts[@]}"; do
        left=$((left + $(ssh "$h" "tmux ls 2> /dev/null | grep -c '^kfg4lv_L24'" 2> /dev/null || echo 0)))
    done
    echo "[$(ts)] L24: $left jobs running"
    [[ $left == 0 ]] && break
    sleep 600
done
# collect only now: every writer has exited
for h in "${hosts[@]}"; do
    rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
        --exclude='*' "$h:$PWD/$C/" "$C/" || echo "collect failed: $h"
done
echo "[$(ts)] L24 rows home: $(cat $C/L24/g4_*/s*gpu.jsonl | wc -l) / $(python3 -c "import json;print(sum(len(g['wp']) for g in json.load(open('$C/jobs_L24.json'))['groups']))")"
.venv/bin/python scripts/compare_kf_g4_levels.py "$OUT" > "$C/compare.log" 2>&1 \
    && echo "[$(ts)] comparison -> $C/summary.txt, $C/figs" || echo "[$(ts)] comparison failed (see $C/compare.log)"
echo "[$(ts)] done"
