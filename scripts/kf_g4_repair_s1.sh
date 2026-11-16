#!/usr/bin/env bash
# Repair (2026-11-12): shard 1 of the g4 = 4.55..6.00 MHz band rows was lost. On 2026-11-11
# ~16:45 an ad-hoc rsync (remote -> home, s*of4.jsonl) copied the remote boxes' stale 2-row
# copy of lcs-akj-06's own s1of4.jsonl over the live local file while that shard was still
# appending, so 123 of its 125 rows per g4 never reached disk (its s1of4.log shows them run).
# This re-runs that shard with the identical leak_sweep.py call (it skips the 2 rows present):
# 30 g4 values spread over 05-08, each with --workers 9. Each box writes g4_<g>/s1of4.jsonl in
# its own tree; they are pulled home at the end (each remote file is a superset of home's).
#   nohup setsid scripts/kf_g4_repair_s1.sh > results/logs/kf_g4_repair_s1.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
WORKERS=${WORKERS:-9}
hosts=(lcs-akj-05.syr.edu "$(hostname)" lcs-akj-07.syr.edu lcs-akj-08.syr.edu)
tags=($(for g in $(seq -f %.2f 4.55 0.05 6.00); do echo "g4_${g/./p}"; done))
export HOSTS="${hosts[*]}"
scripts/grid.sh sync || exit 1
mkdir -p "$OUT/repair_s1"
sess=()
for k in "${!tags[@]}"; do
    t=${tags[$k]} h=${hosts[$((k % 4))]}
    d=$OUT/$t
    cmd=".venv/bin/python scripts/leak_sweep.py $d --wp 1.500:2.000:0.001 --etas 2 --levels 16 --shard 1/4 --workers $WORKERS"
    cat > "$OUT/repair_s1/$t.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LEAK_DEVICE=$d/device.json
scripts/provenance.sh $d s1of4_repair_${h%%.*} -- "LEAK_DEVICE=$d/device.json $cmd" || exit 1
exec $cmd > $d/s1of4_repair.log 2>&1
EOS
    if [[ "$h" == "$(hostname)" ]]; then
        tmux new-session -d -s "kfg4rep_$t" "bash $OUT/repair_s1/$t.sh"
    else
        rsync -a "$OUT/repair_s1/$t.sh" "$h:$PWD/$OUT/repair_s1/" 2> /dev/null ||
            { ssh "$h" "mkdir -p $PWD/$OUT/repair_s1" && rsync -a "$OUT/repair_s1/$t.sh" "$h:$PWD/$OUT/repair_s1/"; }
        # the remote's s1of4.jsonl must hold the 2 surviving rows (it does: the stale copy)
        ssh "$h" "cd $PWD && tmux new-session -d -s kfg4rep_$t 'bash $OUT/repair_s1/$t.sh'" || exit 1
    fi
    sess+=("$h:kfg4rep_$t:$t")
    echo "[$(ts)] $t -> ${h%%.*}"
done
while :; do
    left=0
    for e in "${sess[@]}"; do
        IFS=: read -r h n t <<< "$e"
        if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
        else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
    done
    echo "[$(ts)] $left repair jobs running"
    [[ $left == 0 ]] && break
    sleep 300
done
# pull each remote's repaired shard file home (only after its writer has exited)
for e in "${sess[@]}"; do
    IFS=: read -r h n t <<< "$e"
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -a "$h:$PWD/$OUT/$t/s1of4.jsonl" "$h:$PWD/$OUT/$t/s1of4_repair.log" "$OUT/$t/" || echo "pull failed: $h $t"
    rsync -a "$h:$PWD/$OUT/$t/provenance/" "$OUT/$t/provenance/"
done
bad=0
for t in "${tags[@]}"; do
    n=$(cat $OUT/$t/s*of4.jsonl | wc -l); [[ $n == 501 ]] || { echo "$t: $n/501"; bad=1; }
done
[[ $bad == 0 ]] && echo "[$(ts)] all 30 g4 values complete (501/501)"
.venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" > "$OUT/plot.log" 2>&1 && echo "[$(ts)] plots redrawn"
echo "[$(ts)] done"
