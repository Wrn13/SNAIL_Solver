#!/usr/bin/env bash
# Finish stage D of the transmon-quartic g4 map on the idle GPUs (2026-11-16, user request).
# Stage D (scripts/kf_g4_tq_fill_d.sh, run by another session) had one slot left, 06 GPU0,
# running at 2.5 s/pt because it shares the GPU with the strip worker, while 05/07/08 sat idle.
# This pauses that worker (SIGSTOP: its tmux session stays alive, so the stage-D driver keeps
# waiting), runs the still-missing jobs_D points on 05:0, 07:0 and the seven 08 MIG slices
# (rows in s<first>of29gpu.jsonl, distinct from the s*of40 files), collects only those files,
# checks jobs_D is complete, then kills the paused worker; the stage-D driver then collects and
# verifies as usual. If anything is missing the paused worker is resumed instead.
#   D_PID=327678 nohup setsid scripts/kf_g4_tq_fill_d2.sh > results/logs/kf_g4_tq_fill_d2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12}
D_PID=${D_PID:?pid of the local stage-D leak_sweep_gpu.py}
D_SESS=${D_SESS:-kfg4tq_D_lcs-akj-06_dev0}
source scripts/gpu_slots.sh
kill -STOP "$D_PID" || exit 1
echo "[$(ts)] paused local stage-D worker $D_PID"
# the remote stage-D slots have exited: bring their own s*of40 files home first, so the missing
# set below is the true remainder (first attempt at 18:49 used local rows only -> 12,001 points)
collect
SLOTS=("lcs-akj-05.syr.edu:0:11" "lcs-akj-07.syr.edu:0:11")
for k in 0 1 2 3 4 5 6; do SLOTS+=("lcs-akj-08.syr.edu:$k:1"); done
NSH=29
declare -A SLOT_FIRST=()
n0=0
for s in "${SLOTS[@]}"; do IFS=: read -r h d w <<< "$s"; SLOT_FIRST[$s]=$n0; n0=$((n0 + w)); done

collect                      # D2 rows from an earlier attempt, if any
sleep 5
.venv/bin/python - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
D = json.load(open(os.path.join(out, "jobs_D.json")))
groups, n = [], 0
for g in D["groups"]:
    got = set()
    for f in glob.glob(os.path.join(g["out"], "s*gpu.jsonl")):
        for l in open(f):
            try: got.add(round(json.loads(l)["w_p_GHz"], 6))
            except (ValueError, KeyError): pass
    miss = [w for w in g["wp"] if round(float(w), 6) not in got]
    if miss:
        groups.append({**g, "wp": miss})
        n += len(miss)
json.dump({**D, "groups": groups}, open(os.path.join(out, "jobs_D2.json"), "w"))
print(f"stage D2: {n} points still missing in {len(groups)} g4 folders")
EOF
J=$OUT/jobs_D2.json
for h in "${remote[@]}"; do rsync -a "$J" "$h:$PWD/$J" || { kill -CONT "$D_PID"; exit 1; }; done
launch_stage D2 "$J" kfg4tq || { kill -CONT "$D_PID"; exit 1; }
echo "[$(ts)] stage D2: ${#SESS[@]} GPU slots"
WAIT=60
while :; do
    left=0
    for e in "${SESS[@]}"; do
        h=${e%%:*} n=${e#*:}
        ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1))
    done
    echo "[$(ts)] stage D2: $left running"
    [[ $left == 0 ]] && break
    sleep $WAIT
done
collect
echo "[$(ts)] rows home: $(cat $OUT/g4_*/s*gpu.jsonl | wc -l)"
if .venv/bin/python scripts/check_jobs_complete.py "$OUT/jobs_D.json" | head -3 \
   && .venv/bin/python scripts/check_jobs_complete.py "$OUT/jobs_D.json" > /dev/null; then
    kill -KILL "$D_PID"; tmux kill-session -t "$D_SESS" 2> /dev/null
    echo "[$(ts)] jobs_D complete; paused worker $D_PID killed (stage-D driver will collect + verify)"
else
    kill -CONT "$D_PID"
    echo "[$(ts)] jobs_D still incomplete: resumed worker $D_PID"
fi
echo "[$(ts)] done"
