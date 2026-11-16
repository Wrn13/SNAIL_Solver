#!/usr/bin/env bash
# The g4 x w_p leakage maps again, with the transmon-quartic model (2026-11-12, user request):
#   H = g3 Phi_S^3 + g4 Phi_S^4 + sum_i alpha_i/12 Phi_i^4   (snail_solver/transmon_quartic_coupler.py)
# Same grid and pulse as results/g4_scan/kf_g4_scan_eta2_2026-11-10 (|eta| 2, 16 levels, uncalibrated
# sin^3, 69.4 ns; 122 g4 values 0..6 MHz, w_p 0.010..2.000 GHz at 1 MHz), devices identical but
# for "transmon_quartic": true. GPU solver (scripts/leak_sweep_gpu.py, --cr 0.3), two stages:
#   A  coarse: g4 every 0.1 MHz (+ 3.54) x w_p every 10 MHz  (~12k points, ~1-2 h)
#   B  fill:   the full grid (done points skipped)          (~230k points)
# After each stage: maps, good-frequency table, and the comparison with the current model
# (scripts/plot_kf_g4_compare.py). Waits for WAIT_PIDS first.
#   WAIT_PIDS=... nohup setsid scripts/kf_g4_tq_gpu.sh > results/logs/kf_g4_tq_gpu.log 2>&1 &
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

python3 - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
g4 = lambda d: float(d.rsplit("_", 1)[1].replace("p", "."))
dirs = sorted(glob.glob(os.path.join(out, "g4_*")), key=g4)
full = [round(0.010 + 0.001 * k, 3) for k in range(1991)]
coarse = [round(0.010 + 0.010 * k, 3) for k in range(200)]
for stage, sel, wps in (("A", lambda g: abs(g * 10 - round(g * 10)) < 1e-6 or abs(g - 3.54) < 1e-9, coarse),
                        ("B", lambda g: True, full)):
    groups = [{"device": os.path.join(d, "device.json"), "out": d, "wp": wps} for d in dirs if sel(g4(d))]
    json.dump({"eta": 2.0, "levels": 16, "groups": groups}, open(os.path.join(out, f"jobs_{stage}.json"), "w"))
    print(f"stage {stage}: {len(groups)} g4 x {len(wps)} w_p")
EOF

# slot = host:device:shares (shares ~ measured speed: a GH200 ~11x a 1g.12gb MIG slice)
SLOTS=("lcs-akj-05.syr.edu:0:11" "$(hostname):0:11" "lcs-akj-07.syr.edu:0:11")
for k in 0 1 2 3 4 5 6; do SLOTS+=("lcs-akj-08.syr.edu:$k:1"); done
NSH=40
remote=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)
export HOSTS="lcs-akj-05.syr.edu $(hostname) lcs-akj-07.syr.edu lcs-akj-08.syr.edu"
scripts/grid.sh sync || exit 1

collect() {   # only after every writer of the stage has exited
    for h in "${remote[@]}"; do
        rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
            --exclude='*' "$h:$PWD/$OUT/" "$OUT/" || echo "collect failed: $h"
    done
}

for ST in A B; do
    J=$OUT/jobs_$ST.json
    for h in "${remote[@]}"; do
        ssh "$h" "mkdir -p $PWD/$OUT" && rsync -a --exclude='s*gpu.jsonl' "$OUT/" "$h:$PWD/$OUT/" || exit 1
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
    collect
    echo "[$(ts)] stage $ST rows home: $(cat $OUT/g4_*/s*gpu.jsonl | wc -l)"
    .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT" > "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/kf_g4_good_table.py "$OUT" >> "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/plot_kf_g4_compare.py "$CUR" "$OUT" >> "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: maps + comparison -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
