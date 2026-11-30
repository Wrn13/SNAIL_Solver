# Shared GPU-slot helpers for the sharded leak_sweep_gpu.py drivers (2026-11-16).
# Source after setting OUT and cd-ing to the repo:   source scripts/gpu_slots.sh
#
# Why: the old per-driver collect() pulled EVERY s*gpu.jsonl from each remote box. Each box
# also holds stale copies of the other boxes' shard files (pushed before launch), so the
# later pulls overwrote fresh rows with stale copies: kf_g4_tq_fill.sh lost 3 x 14,740 rows on
# 2026-11-16 (two recovered from the boxes, the local box's share recomputed). collect() here
# pulls from each box only the files its own slots wrote, and never replaces a newer local file.

# slot = host:device:shares (shares ~ measured speed: a GH200 ~11x a 1g.12gb MIG slice)
SLOTS=("lcs-akj-05.syr.edu:0:11" "$(hostname):0:11" "lcs-akj-07.syr.edu:0:11")
for _k in 0 1 2 3 4 5 6; do SLOTS+=("lcs-akj-08.syr.edu:$_k:1"); done
NSH=40
remote=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu)
export HOSTS="lcs-akj-05.syr.edu $(hostname) lcs-akj-07.syr.edu lcs-akj-08.syr.edu"
# GPU_EXCLUDE="lcs-akj-08.syr.edu ...": leave those boxes out (slots, remotes, sync hosts); NSH
# becomes the remaining share count, so shard files are s<i>of<NSH>gpu.jsonl with that NSH.
if [[ -n "${GPU_EXCLUDE:-}" ]]; then
    _keep=() _rem=() _hosts=() NSH=0
    for _s in "${SLOTS[@]}"; do
        IFS=: read -r _h _d _w <<< "$_s"
        [[ " $GPU_EXCLUDE " == *" $_h "* ]] && continue
        _keep+=("$_s"); NSH=$((NSH + _w))
    done
    for _h in "${remote[@]}"; do [[ " $GPU_EXCLUDE " == *" $_h "* ]] || _rem+=("$_h"); done
    for _h in $HOSTS; do [[ " $GPU_EXCLUDE " == *" $_h "* ]] || _hosts+=("$_h"); done
    SLOTS=("${_keep[@]}") remote=("${_rem[@]}")
    export HOSTS="${_hosts[*]}"
fi

ts() { date '+%F %T'; }

# first shard index of each slot: its rows go to <out>/s<first>of<NSH>gpu.jsonl
declare -A SLOT_FIRST=()
_next=0
for _s in "${SLOTS[@]}"; do
    IFS=: read -r _h _d _w <<< "$_s"
    SLOT_FIRST[$_s]=$_next
    _next=$((_next + _w))
done

push_out() {   # copy OUT (devices, jobs, rows so far) to every remote box
    for h in "${remote[@]}"; do
        ssh "$h" "mkdir -p $PWD/$OUT" && rsync -a "$OUT/" "$h:$PWD/$OUT/" || return 1
    done
}

collect() {    # only after every writer of the stage has exited
    local h s sh dev w inc
    for h in "${remote[@]}"; do
        inc=()
        for s in "${SLOTS[@]}"; do
            IFS=: read -r sh dev w <<< "$s"
            [[ "$sh" == "$h" ]] || continue
            inc+=(--include="s${SLOT_FIRST[$s]}of${NSH}gpu.jsonl" --include="*_${h%%.*}_dev${dev}*")
        done
        rsync -a -u --include='*/' "${inc[@]}" --exclude='*' "$h:$PWD/$OUT/" "$OUT/" \
            || echo "[$(ts)] collect failed: $h"
    done
}

# launch_stage ST JOBS PREFIX  -> sets SESS (host:session); a slot whose session is still
# alive is left running (resume after a driver restart)
launch_stage() {
    local ST=$1 J=$2 PREFIX=$3 s h dev w idx tag cmd n
    SESS=()
    for s in "${SLOTS[@]}"; do
        IFS=: read -r h dev w <<< "$s"
        idx=$(seq -s, "${SLOT_FIRST[$s]}" $((SLOT_FIRST[$s] + w - 1)))
        tag=${ST}_${h%%.*}_dev$dev
        n=${PREFIX}_$tag
        SESS+=("$h:$n")
        if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && continue
        else ssh "$h" "tmux has-session -t $n 2> /dev/null" && continue; fi
        cmd=".venv/bin/python scripts/${SWEEP_SCRIPT:-leak_sweep_gpu.py} --jobs $J --shard $idx/$NSH --batch ${SWEEP_BATCH:-64} --cr 0.3"
        cat > "$OUT/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
scripts/provenance.sh $OUT gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || exit 1
exec $cmd > $OUT/logs/$tag.log 2>&1
EOS
        if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "$n" "bash $OUT/launch/$tag.sh"
        else rsync -a "$OUT/launch/$tag.sh" "$h:$PWD/$OUT/launch/" &&
            ssh "$h" "cd $PWD && tmux new-session -d -s $n 'bash $OUT/launch/$tag.sh'" || return 1
        fi
    done
}

wait_stage() {  # wait_stage ST : until no session in SESS is alive
    local ST=$1 left e h n
    while :; do
        left=0
        for e in "${SESS[@]}"; do
            h=${e%%:*} n=${e#*:}
            if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
            else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
        done
        echo "[$(ts)] stage $ST: $left running"
        [[ $left == 0 ]] && break
        sleep 600
    done
}

# check_stage ST JOBS GLOB : collect, report rows, verify against the job file; returns 1 if incomplete
check_stage() {
    local ST=$1 J=$2 G=$3 before after
    before=$(cat $G 2> /dev/null | wc -l)
    collect
    after=$(cat $G 2> /dev/null | wc -l)
    (( after >= before )) || echo "[$(ts)] WARNING: rows dropped in collect ($before -> $after)"
    echo "[$(ts)] stage $ST rows home: $after"
    .venv/bin/python scripts/check_jobs_complete.py "$J" | head -3
    .venv/bin/python scripts/check_jobs_complete.py "$J" > /dev/null || { echo "[$(ts)] stage $ST INCOMPLETE"; return 1; }
}
