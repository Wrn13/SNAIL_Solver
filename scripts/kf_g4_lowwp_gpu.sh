#!/usr/bin/env bash
# The w_p = 0.010..1.499 GHz extension of the g4 scan (all 122 g4 values in
# results/g4_scan/kf_g4_scan_eta2_2026-11-10), on the GPUs with scripts/leak_sweep_gpu.py instead of
# the CPU leak_sweep.py (2026-11-11, user request; replaces the queued CPU run, ~40 h).
# leak_sweep_gpu.py needs the jax_engine SinePowerRamp fix of the same day and matched the
# stored QuTiP rows to <= 2e-6 at --cr 0.3 (README of the results dir).
#
# GPU slots, weighted by speed (28 shares): 05, 06 (this box), 07: one full GH200 each,
# 7 shares; 08: 7 MIG 1g.12gb slices, 1 share each. 07's GPU also hosts another user's
# (idle) server; ours only adds compute.
#
#   nohup setsid scripts/kf_g4_lowwp_gpu.sh > results/logs/kf_g4_lowwp_gpu.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
L=$OUT/lowwp
WP=${WP:-0.010:1.499:0.001}
CR=${CR:-0.3}
BATCH=${BATCH:-64}
mkdir -p "$L/logs"
python3 - "$OUT" "$WP" > "$L/jobs.json" <<'EOF'
import glob, json, os, sys
out, wp = sys.argv[1], sys.argv[2]
lo, hi, st = map(float, wp.split(":"))
n = int(round((hi - lo) / st)) + 1
wps = [round(lo + k * st, 6) for k in range(n)]
groups = []
for d in sorted(glob.glob(os.path.join(out, "g4_*")), key=lambda p: float(p.rsplit("_", 1)[1].replace("p", "."))):
    groups.append({"device": os.path.join(d, "device.json"),
                   "out": os.path.join(out, "lowwp", os.path.basename(d)), "wp": wps})
json.dump({"eta": 2.0, "levels": 16, "groups": groups}, sys.stdout)
EOF
echo "[$(ts)] $(python3 -c "import json;j=json.load(open('$L/jobs.json'));print(len(j['groups']),'g4 x',len(j['groups'][0]['wp']),'w_p')") -> $L"

# slot = host:cuda_device:shares
SLOTS=("lcs-akj-05.syr.edu:0:7" "$(hostname):0:7" "lcs-akj-07.syr.edu:0:7")
for k in 0 1 2 3 4 5 6; do SLOTS+=("lcs-akj-08.syr.edu:$k:1"); done
NSH=28
hosts=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)

export HOSTS="lcs-akj-05.syr.edu $(hostname) lcs-akj-07.syr.edu lcs-akj-08.syr.edu"
scripts/grid.sh sync || exit 1

# one launcher file per slot (no nested ssh/tmux/bash quoting)
mkdir -p "$L/launch"
next=0
names=()
for s in "${SLOTS[@]}"; do
    IFS=: read -r h dev w <<< "$s"
    idx=$(seq -s, $next $((next + w - 1))); next=$((next + w))
    tag=${h%%.*}_dev$dev
    cmd=".venv/bin/python scripts/leak_sweep_gpu.py --jobs $L/jobs.json --shard $idx/$NSH --batch $BATCH --cr $CR"
    cat > "$L/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
scripts/provenance.sh $L gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || { echo "provenance failed" > $L/logs/$tag.log; exit 1; }
exec $cmd > $L/logs/$tag.log 2>&1
EOS
    names+=("$h:kfg4gpu_$tag:$tag:$idx")
done
# push ONLY lowwp/ (devices are already on every box; the CPU band shards there are live)
for h in "${hosts[@]}"; do
    ssh "$h" "mkdir -p $PWD/$L" && rsync -a "$L/" "$h:$PWD/$L/" || exit 1
done
sess=()
for e in "${names[@]}"; do
    IFS=: read -r h n tag idx <<< "$e"
    if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "$n" "bash $L/launch/$tag.sh"
    else ssh "$h" "cd $PWD && tmux new-session -d -s $n 'bash $L/launch/$tag.sh'" || { echo "launch failed on $h" >&2; exit 1; }
    fi
    sess+=("$h:$n")
    echo "[$(ts)] $n: shards $idx/$NSH"
done

while :; do
    left=0
    for e in "${sess[@]}"; do
        h=${e%%:*} n=${e#*:}
        if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
        else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
    done
    for h in "${hosts[@]}"; do
        rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
            --exclude='*' "$h:$PWD/$L/" "$L/" 2> /dev/null
    done
    echo "[$(ts)] $left GPU jobs running, $(cat $L/g4_*/s*gpu.jsonl 2> /dev/null | wc -l) rows home"
    [[ $left == 0 ]] && break
    sleep 900
done
.venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" > "$OUT/plot.log" 2>&1 \
    && echo "[$(ts)] plots -> $OUT/figs" || echo "[$(ts)] plot failed (see $OUT/plot.log)"
echo "[$(ts)] done"
