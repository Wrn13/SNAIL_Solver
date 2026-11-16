#!/usr/bin/env bash
# 24-level truncation check, spread version (2026-11-12, user request: stop the in-order L24 run
# once the points cover a good range). The in-order run (kf_g4_levels_gpu.sh) reached only
# g4 = 0..0.60 MHz in g4 order; this stops it and runs every 10th flagged w_p for every
# g4 >= 0.65 MHz (levels_check/jobs_L24_sub.json, 2878 points) on the three full GH200s
# (05, 06, 07; the slow 08 MIG slices are left out), then collects and runs the comparison.
# Rows land in the same levels_check/L24/g4_<g>/ dirs as s<i>of3gpu.jsonl.
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
C=$OUT/levels_check
J=$C/jobs_L24_sub.json
remote=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)

# 1. stop the in-order L24 jobs (by tmux session name) everywhere; their rows stay
for s in $(tmux ls -F '#S' 2> /dev/null | grep '^kfg4lv_L24'); do tmux kill-session -t "$s"; done
for h in "${remote[@]}"; do
    ssh "$h" "for s in \$(tmux ls -F '#S' 2> /dev/null | grep '^kfg4lv_L24'); do tmux kill-session -t \$s; done"
done
echo "[$(ts)] in-order L24 jobs stopped"
sleep 5
# 2. collect what they wrote (writers have exited)
for h in "${remote[@]}"; do
    rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
        --exclude='*' "$h:$PWD/$C/" "$C/" || echo "collect failed: $h"
done
echo "[$(ts)] in-order L24 rows home: $(cat $C/L24/g4_*/s*of28gpu.jsonl | wc -l)"

# 3. spread subsample on the three full GPUs
SLOTS=("lcs-akj-05.syr.edu:0:0" "$(hostname):0:1" "lcs-akj-07.syr.edu:0:2")
for h in lcs-akj-05.syr.edu lcs-akj-07.syr.edu; do rsync -a "$J" "$h:$PWD/$C/" || exit 1; done
sess=()
for s in "${SLOTS[@]}"; do
    IFS=: read -r h dev i <<< "$s"
    tag=L24sub_${h%%.*}
    cmd=".venv/bin/python scripts/leak_sweep_gpu.py --jobs $J --shard $i/3 --batch 64 --cr 0.3"
    cat > "$C/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
scripts/provenance.sh $C/L24 gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || exit 1
exec $cmd > $C/logs/$tag.log 2>&1
EOS
    if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "kfg4lv_$tag" "bash $C/launch/$tag.sh"
    else rsync -a "$C/launch/$tag.sh" "$h:$PWD/$C/launch/" &&
        ssh "$h" "cd $PWD && tmux new-session -d -s kfg4lv_$tag 'bash $C/launch/$tag.sh'" || exit 1
    fi
    sess+=("$h:kfg4lv_$tag")
    echo "[$(ts)] kfg4lv_$tag: shard $i/3"
done
while :; do
    left=0
    for e in "${sess[@]}"; do
        h=${e%%:*} n=${e#*:}
        if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
        else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
    done
    echo "[$(ts)] L24 subsample: $left running"
    [[ $left == 0 ]] && break
    sleep 300
done
for h in lcs-akj-05.syr.edu lcs-akj-07.syr.edu; do
    rsync -a --include='*/' --include='s*of3gpu.jsonl' --include='*.log' --include='provenance/***' \
        --exclude='*' "$h:$PWD/$C/" "$C/" || echo "collect failed: $h"
done
echo "[$(ts)] subsample rows home: $(cat $C/L24/g4_*/s*of3gpu.jsonl | wc -l) / 2878"
.venv/bin/python scripts/compare_kf_g4_levels.py "$OUT" > "$C/compare.log" 2>&1 \
    && echo "[$(ts)] comparison -> $C/summary.txt, $C/figs" || echo "[$(ts)] comparison failed (see $C/compare.log)"
echo "[$(ts)] done"
