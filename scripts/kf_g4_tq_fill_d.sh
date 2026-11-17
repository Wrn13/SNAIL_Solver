#!/usr/bin/env bash
# Fill stage D for the transmon-quartic g4 x w_p map (2026-11-16). Stage C (kf_g4_tq_fill.sh)
# ran every point, but its collect() pulled each remote box's WHOLE copy of every shard file,
# and the boxes held stale pushed copies of the local box's shard (s11of40): the last pull
# overwrote the local stage-C rows (14,740 points). Stage D re-runs exactly the still-missing
# points, and collect() now pulls from each box only the shard files that box wrote.
# Original stage-C header:
# Fill stage C for the transmon-quartic g4 x w_p map (2026-11-16). Stage B of kf_g4_tq_gpu.sh
# filtered done points BEFORE the strided shard split, and each box saw only its own stage-A
# rows, so the boxes dealt different partitions: 60,336 points ran twice and 53,594 never ran
# (scripts/leak_sweep_gpu.py now shards first, then skips done points). This runs exactly the
# missing points (jobs_C.json) on the same slots, then redoes the maps and the comparison.
#   nohup setsid scripts/kf_g4_tq_fill.sh > results/logs/kf_g4_tq_fill.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12}
CUR=${CUR:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
mkdir -p "$OUT/logs" "$OUT/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done

.venv/bin/python - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
B = json.load(open(os.path.join(out, "jobs_B.json")))
groups, n = [], 0
for g in B["groups"]:
    d = os.path.join(out, os.path.basename(g["out"]))
    got = set()
    for f in glob.glob(os.path.join(d, "s*gpu.jsonl")):
        for l in open(f):
            try: got.add(round(json.loads(l)["w_p_GHz"], 6))
            except (ValueError, KeyError): pass
    miss = [w for w in g["wp"] if round(float(w), 6) not in got]
    if miss:
        groups.append({"device": os.path.join(d, "device.json"), "out": d, "wp": miss})
        n += len(miss)
json.dump({"eta": B["eta"], "levels": B["levels"], "groups": groups}, open(os.path.join(out, "jobs_D.json"), "w"))
print(f"stage D: {n} missing points in {len(groups)} g4 folders")
EOF

# slot = host:device:shares (shares ~ measured speed: a GH200 ~11x a 1g.12gb MIG slice)
SLOTS=("lcs-akj-05.syr.edu:0:11" "$(hostname):0:11" "lcs-akj-07.syr.edu:0:11")
for k in 0 1 2 3 4 5 6; do SLOTS+=("lcs-akj-08.syr.edu:$k:1"); done
NSH=40
remote=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)
export HOSTS="lcs-akj-05.syr.edu $(hostname) lcs-akj-07.syr.edu lcs-akj-08.syr.edu"
scripts/grid.sh sync || exit 1

collect() {   # only after every writer of the stage has exited; each box's OWN shard files only
    local next=0 s h dev w
    declare -A own
    for s in "${SLOTS[@]}"; do
        IFS=: read -r h dev w <<< "$s"
        own[$h]+=" --include=s${next}of${NSH}gpu.jsonl"; next=$((next + w))
    done
    for h in "${remote[@]}"; do
        rsync -a --include='*/' ${own[$h]} --include="logs/${ST}_${h%%.*}_*.log" --include='provenance/***' \
            --exclude='*' "$h:$PWD/$OUT/" "$OUT/" || echo "collect failed: $h"
    done
}

for ST in D; do
    J=$OUT/jobs_$ST.json
    for h in "${remote[@]}"; do
        # push the rows too (no writer runs now): the boxes only have the pre-move path, and
        # collect() copies their shard files home whole, so each remote file must start as a
        # superset of the local one (see memory: never-pull-live-shards)
        ssh "$h" "mkdir -p $PWD/$OUT" && rsync -a "$OUT/" "$h:$PWD/$OUT/" || exit 1
    done
    next=0 sess=()
    for s in "${SLOTS[@]}"; do
        IFS=: read -r h dev w <<< "$s"
        idx=$(seq -s, $next $((next + w - 1))); next=$((next + w))
        tag=${ST}_${h%%.*}_dev$dev
        cmd=".venv/bin/python scripts/leak_sweep_gpu.py --jobs $J --shard $idx/$NSH --batch 64 --cr 0.3"
        cat > "$OUT/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
scripts/provenance.sh $OUT gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || exit 1
exec $cmd > $OUT/logs/$tag.log 2>&1
EOS
        if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "kfg4tq_$tag" "bash $OUT/launch/$tag.sh"
        else rsync -a "$OUT/launch/$tag.sh" "$h:$PWD/$OUT/launch/" &&
            ssh "$h" "cd $PWD && tmux new-session -d -s kfg4tq_$tag 'bash $OUT/launch/$tag.sh'" || exit 1
        fi
        sess+=("$h:kfg4tq_$tag")
    done
    echo "[$(ts)] stage $ST: ${#sess[@]} GPU jobs launched"
    while :; do
        left=0
        for e in "${sess[@]}"; do
            h=${e%%:*} n=${e#*:}
            if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
            else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
        done
        echo "[$(ts)] stage $ST: $left running"
        [[ $left == 0 ]] && break
        sleep 600
    done
    before=$(cat $OUT/g4_*/s*gpu.jsonl | wc -l)
    collect
    after=$(cat $OUT/g4_*/s*gpu.jsonl | wc -l)
    (( after >= before )) || echo "[$(ts)] WARNING: rows dropped in collect ($before -> $after)"
    echo "[$(ts)] stage $ST rows home: $(cat $OUT/g4_*/s*gpu.jsonl | wc -l)"
    .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT" > "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/kf_g4_good_table.py "$OUT" >> "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/plot_kf_g4_compare.py "$CUR" "$OUT" >> "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: maps + comparison -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
.venv/bin/python scripts/check_jobs_complete.py "$OUT/jobs_D.json" || echo "[$(ts)] WARNING: stage D incomplete"
echo "[$(ts)] done"
