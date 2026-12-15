#!/usr/bin/env bash
# Free a cluster box NOW and finish its sharded GPU sweeps on the other boxes (2026-12-15).
#
#   scripts/evacuate_box.sh -n             # dry run: list what is on 08 and where it would go
#   scripts/evacuate_box.sh                # evacuate lcs-akj-08 onto 05, 07 and this box
#   scripts/evacuate_box.sh BOX [TARGET ...]
#
# Run it on the home box (where the drivers and results/ live). Steps:
#   1. list our tmux sessions on BOX; a session started as "bash <OUT>/launch/<tag>.sh" whose
#      launch script runs a leak_sweep_*gpu.py --jobs/--shard sweep is TRANSFERABLE
#   2. kill EVERY session of ours on BOX (transferable or not) and wait until our processes exit
#   3. pull home only the shard files those slots wrote (rsync -u) and trim a row cut off by the kill
#   4. copy the run to the target without overwriting anything there (--ignore-existing), then the
#      moved shard files themselves (the target's copies are launch-time stale ones, no writer)
#   5. relaunch each slot's SAME --shard on a target GPU, in a tmux session with the SAME name,
#      preallocation off so it can share the GPU; the runner skips points already in the rows
#   6. record "<slot> <host> <dev> <session>" in <OUT>/launch/moved
# Drivers that source scripts/gpu_slots.sh read <OUT>/launch/moved on every wait/collect/launch,
# so a waiting driver follows the move and later stages keep the slot off BOX. Drivers with their
# own collect() do not: collect those runs by hand once the moved sessions exit.
# Sessions that are not transferable are killed and listed: resume them by hand.
set -uo pipefail
cd "$(dirname "$0")/.."

SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10)
ts() { date '+%F %T'; }
is_local() { [[ "$1" == "$(hostname)" || "$1" == "$(hostname -s)" || "$1" == localhost ]]; }
on() { if is_local "$1"; then bash -c "$2"; else "${SSH[@]}" "$1" "$2"; fi; }
full() {       # 08 / lcs-akj-08 -> lcs-akj-08.syr.edu; this box -> $(hostname), as gpu_slots.sh names it
    local h
    case $1 in 0[5-8]) h=lcs-akj-$1.syr.edu ;; lcs-akj-0[5-8]) h=$1.syr.edu ;; *) h=$1 ;; esac
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    echo "$h"
}
DRY=0
[[ "${1:-}" == "-n" ]] && { DRY=1; shift; }
BOX=$(full "${1:-08}"); shift || true
TARGETS=()
for t in "${@:-05 07 $(hostname)}"; do for u in $t; do TARGETS+=("$(full "$u")"); done; done
TDEV=0          # the GH200 boxes expose one GPU
for t in "${TARGETS[@]}"; do [[ "$t" == "$BOX" ]] && { echo "target list contains $BOX"; exit 1; }; done
is_local "$BOX" && { echo "run this from another box than $BOX"; exit 1; }

# 1. what runs on BOX
mapfile -t PANES < <(on "$BOX" "tmux list-panes -a -F '#{session_name}|#{pane_start_command}' 2> /dev/null" | sort -u)
MOVE=() OTHER=()
for p in "${PANES[@]}"; do
    sess=${p%%|*} start=${p#*|}
    if [[ "$start" =~ bash\ ([^\ \"\']+)/launch/([^\ \"\']+)\.sh ]]; then
        out=${BASH_REMATCH[1]} tag=${BASH_REMATCH[2]}
        line=$(on "$BOX" "cat $PWD/$out/launch/$tag.sh 2> /dev/null" | grep -E '^exec .*leak_sweep_.*gpu\.py .*--jobs .*--shard ')
        dev=$(on "$BOX" "cat $PWD/$out/launch/$tag.sh" | sed -n 's/.*CUDA_VISIBLE_DEVICES=\([0-9]*\).*/\1/p' | head -1)
        if [[ -n "$line" && -n "$dev" ]]; then
            MOVE+=("$sess|$out|$tag|$dev|$line"); continue
        fi
    fi
    OTHER+=("$sess  ($start)")
done
echo "[$(ts)] $BOX: ${#MOVE[@]} transferable GPU shard sessions, ${#OTHER[@]} other sessions"
for o in "${OTHER[@]}"; do echo "  KILL ONLY: $o"; done
k=0
for m in "${MOVE[@]}"; do
    IFS='|' read -r sess out tag dev line <<< "$m"
    echo "  move: $sess ($out, dev $dev) -> ${TARGETS[k % ${#TARGETS[@]}]}"; k=$((k + 1))
done
(( DRY )) && { echo "dry run: nothing touched"; exit 0; }
(( ${#PANES[@]} )) || { echo "nothing of ours on $BOX"; exit 0; }

# Hold every moved run's driver in wait_stage until its slots are relaunched (gpu_slots.sh checks it).
OUTS=$(for m in "${MOVE[@]}"; do IFS='|' read -r _ o _ <<< "$m"; echo "$o"; done | sort -u)
for o in $OUTS; do touch "$o/launch/evacuating"; done
trap 'for o in $OUTS; do rm -f "$o/launch/evacuating"; done' EXIT

# 2. kill everything of ours on BOX, then wait for our processes to exit
on "$BOX" "tmux kill-server 2> /dev/null; true"
for i in $(seq 60); do
    on "$BOX" "pgrep -u \$(id -u) -f '[l]eak_sweep|[s]nail_solver|[f]loquet' > /dev/null" || break
    (( i == 30 )) && on "$BOX" "pkill -KILL -u \$(id -u) -f '[l]eak_sweep|[s]nail_solver|[f]loquet'"
    sleep 1
done
on "$BOX" "pgrep -u \$(id -u) -f '[l]eak_sweep|[s]nail_solver|[f]loquet'" && { echo "[$(ts)] processes still alive on $BOX"; exit 1; }
echo "[$(ts)] $BOX is free of our jobs"

# 3-6. per moved slot
k=0
for m in "${MOVE[@]}"; do
    IFS='|' read -r sess out tag dev line <<< "$m"
    to=${TARGETS[k % ${#TARGETS[@]}]}; k=$((k + 1))
    shard=$(sed -n 's/.*--shard \([0-9,]*\)\/\([0-9]*\).*/\1 \2/p' <<< "$line")
    read -r idx nsh <<< "$shard"
    first=${idx%%,*} w=$(tr ',' '\n' <<< "$idx" | wc -l)
    file="s${first}of${nsh}gpu.jsonl" logs="*_${BOX%%.*}_dev${dev}*"
    filt=(--include='*/' --include="$file" --include="$logs" --exclude='*')
    rsync -a -u "${filt[@]}" "$BOX:$PWD/$out/" "$out/" || { echo "pull failed: $sess"; continue; }
    find "$out" -name "$file" -print0 | xargs -0 -r .venv/bin/python -c '
import sys
for p in sys.argv[1:]:                      # drop a last row cut off by the kill
    b = open(p, "rb").read()
    if b and not b.endswith(b"\n"):
        open(p, "wb").write(b[:b.rfind(b"\n") + 1]); print("  trimmed a partial row:", p)'
    if ! is_local "$to"; then
        on "$to" "mkdir -p $PWD/$out" &&
        rsync -a --ignore-existing "$out/" "$to:$PWD/$out/" &&
        rsync -a "${filt[@]}" "$out/" "$to:$PWD/$out/" || { echo "push failed: $sess -> $to"; continue; }
    fi
    cmd=${line#exec } cmd=${cmd%% >*}
    cat > "$out/launch/$tag.mv.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$TDEV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
scripts/provenance.sh $out gpu_${tag}_mv -- "CUDA_VISIBLE_DEVICES=$TDEV XLA_PYTHON_CLIENT_PREALLOCATE=false $cmd" || exit 1
exec $cmd >> $out/logs/${tag}.mv.log 2>&1
EOS
    is_local "$to" || rsync -a "$out/launch/$tag.mv.sh" "$to:$PWD/$out/launch/"
    on "$to" "cd $PWD && tmux new-session -d -s $sess 'bash $out/launch/$tag.mv.sh'" || { echo "launch failed: $sess on $to"; continue; }
    echo "$BOX:$dev:$w $to $TDEV $sess" >> "$out/launch/moved"
    echo "[$(ts)] $sess -> $to (shard $idx/$nsh)"
done
echo "[$(ts)] done. Watch: ssh <target> tmux ls; rows come home through the driver's collect."
