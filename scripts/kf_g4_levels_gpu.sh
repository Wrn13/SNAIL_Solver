#!/usr/bin/env bash
# Coupler-truncation check for the g4 scan (2026-11-11, user request): re-run every point of
# results/g4_scan/kf_g4_scan_eta2_2026-11-10 whose 16-level row has top_max > THRESH (population in
# the top coupler level) with MORE coupler levels, on the GPUs (scripts/leak_sweep_gpu.py):
#   24 levels for every flagged point; also 32 levels for the flagged points with g4 < 1 MHz
#   (strongly negative K, where the coupler heats almost everywhere).
# Rows go to $OUT/levels_check/L<N>/g4_<g>/ (never mixed with the 16-level rows); the
# comparison (16 vs 24 vs 32 per point) is written by scripts/compare_kf_g4_levels.py.
#
# Waits for WAIT_PIDS (the 16-level drivers) first, then builds the job lists from all rows.
#   WAIT_PIDS="..." nohup setsid scripts/kf_g4_levels_gpu.sh > results/logs/kf_g4_levels_gpu.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
C=$OUT/levels_check
THRESH=${THRESH:-1e-3}
CR=${CR:-0.3}
BATCH=${BATCH:-64}
mkdir -p "$C/logs" "$C/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 300; done
done

python3 - "$OUT" "$THRESH" <<'EOF'
import glob, json, os, sys
out, th = sys.argv[1], float(sys.argv[2])
flag = {}
for d in glob.glob(os.path.join(out, "g4_*")):
    g = os.path.basename(d)
    for f in glob.glob(os.path.join(d, "s*of*.jsonl")) + glob.glob(os.path.join(out, "lowwp", g, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("top_max", 0) > th:
                flag.setdefault(g, set()).add(round(r["w_p_GHz"], 6))
g4 = lambda g: float(g.split("_")[1].replace("p", "."))
for lv, sel in ((24, lambda g: True), (32, lambda g: g4(g) < 1.0)):
    groups = [{"device": os.path.join(out, g, "device.json"),
               "out": os.path.join(out, "levels_check", f"L{lv}", g), "wp": sorted(w)}
              for g, w in sorted(flag.items(), key=lambda x: g4(x[0])) if sel(g)]
    json.dump({"eta": 2.0, "levels": lv, "threshold_top_max": th, "groups": groups},
              open(os.path.join(out, "levels_check", f"jobs_L{lv}.json"), "w"))
    print(f"L{lv}: {sum(len(x['wp']) for x in groups)} points over {len(groups)} g4 values")
EOF

SLOTS=("lcs-akj-05.syr.edu:0:7" "$(hostname):0:7" "lcs-akj-07.syr.edu:0:7")
for k in 0 1 2 3 4 5 6; do SLOTS+=("lcs-akj-08.syr.edu:$k:1"); done
NSH=28
hosts=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)
export HOSTS="lcs-akj-05.syr.edu $(hostname) lcs-akj-07.syr.edu lcs-akj-08.syr.edu"
scripts/grid.sh sync || exit 1

for LV in 24 32; do
    J=$C/jobs_L$LV.json
    names=() next=0
    for s in "${SLOTS[@]}"; do
        IFS=: read -r h dev w <<< "$s"
        idx=$(seq -s, $next $((next + w - 1))); next=$((next + w))
        tag=L${LV}_${h%%.*}_dev$dev
        cmd=".venv/bin/python scripts/leak_sweep_gpu.py --jobs $J --shard $idx/$NSH --batch $BATCH --cr $CR"
        cat > "$C/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
scripts/provenance.sh $C/L$LV gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || { echo "provenance failed" > $C/logs/$tag.log; exit 1; }
exec $cmd > $C/logs/$tag.log 2>&1
EOS
        names+=("$h:kfg4lv_$tag:$tag")
    done
    for h in "${hosts[@]}"; do
        ssh "$h" "mkdir -p $PWD/$C" && rsync -a "$C/" "$h:$PWD/$C/" || exit 1
    done
    sess=()
    for e in "${names[@]}"; do
        IFS=: read -r h n tag <<< "$e"
        if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "$n" "bash $C/launch/$tag.sh"
        else ssh "$h" "cd $PWD && tmux new-session -d -s $n 'bash $C/launch/$tag.sh'" || exit 1
        fi
        sess+=("$h:$n")
    done
    echo "[$(ts)] L$LV: ${#sess[@]} GPU jobs launched"
    while :; do
        left=0
        for e in "${sess[@]}"; do
            h=${e%%:*} n=${e#*:}
            if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
            else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
        done
        for h in "${hosts[@]}"; do
            rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
                --exclude='*' "$h:$PWD/$C/" "$C/" 2> /dev/null
        done
        echo "[$(ts)] L$LV: $left running, $(cat $C/L$LV/g4_*/s*gpu.jsonl 2> /dev/null | wc -l) rows home"
        [[ $left == 0 ]] && break
        sleep 600
    done
done
.venv/bin/python scripts/compare_kf_g4_levels.py "$OUT" > "$C/compare.log" 2>&1 \
    && echo "[$(ts)] comparison -> $C/summary.txt, $C/figs" || echo "[$(ts)] comparison failed (see $C/compare.log)"
echo "[$(ts)] done"
