#!/usr/bin/env bash
# Resume stage C of g4_order_scan.sh on other boxes (user request 2026-12-14: "move it to the
# other boxes"). 08's 7 MIG shards were stopped at 1571/14000 points and their rows collected
# home first; this pushes OUT (rows included) and relaunches the SAME jobs_C.json on the slots
# left after GPU_EXCLUDE. Sharding is over the full job list; each shard then skips points already
# present in any s*of*.jsonl (leak_sweep_gpu.done_points), so the finished rows are not redone.
# JAX preallocation is off so these shards can share a GH200 with the g4_fix_and_tq_ext.sh TB stage.
#   OUT=results/g4_scan/g4_order_scan_tq_kf_eta2_2026-12-14 \
#       nohup setsid scripts/g4_order_scan_move.sh > results/logs/g4_order_scan_move.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
export GPU_EXCLUDE=${GPU_EXCLUDE-"$(hostname) lcs-akj-08.syr.edu"}
export SWEEP_SCRIPT=leak_sweep_snail_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-64}
source scripts/gpu_slots.sh
J=$OUT/jobs_C.json PREFIX=g4ordmv ST=C
scripts/provenance.sh "$OUT" g4_order_scan_move -- "$0 $*" || exit 1
echo "[$(ts)] slots: ${SLOTS[*]} (NSH $NSH)"
.venv/bin/python scripts/check_jobs_complete.py "$J" | head -1
push_out || exit 1

SESS=()
for s in "${SLOTS[@]}"; do
    IFS=: read -r h dev w <<< "$s"
    idx=$(seq -s, "${SLOT_FIRST[$s]}" $((SLOT_FIRST[$s] + w - 1)))
    tag=mv${ST}_${h%%.*}_dev$dev n=${PREFIX}_$tag
    SESS+=("$h:$n")
    if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && continue
    else ssh "$h" "tmux has-session -t $n 2> /dev/null" && continue; fi
    cmd=".venv/bin/python scripts/$SWEEP_SCRIPT --jobs $J --shard $idx/$NSH --batch $SWEEP_BATCH --cr 0.3"
    cat > "$OUT/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
scripts/provenance.sh $OUT gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev XLA_PYTHON_CLIENT_PREALLOCATE=false $cmd" || exit 1
exec $cmd > $OUT/logs/$tag.log 2>&1
EOS
    if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "$n" "bash $OUT/launch/$tag.sh"
    else rsync -a "$OUT/launch/$tag.sh" "$h:$PWD/$OUT/launch/" &&
        ssh "$h" "cd $PWD && tmux new-session -d -s $n 'bash $OUT/launch/$tag.sh'" || exit 1
    fi
done
echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
wait_stage "$ST"
check_stage "$ST" "$J" "$OUT/map/*/g4_*/s*gpu.jsonl"
.venv/bin/python scripts/plot_g4_order_scan.py "$OUT" > "$OUT/plot_C.log" 2>&1 \
    && echo "[$(ts)] maps -> $OUT/figs" || echo "[$(ts)] plots failed ($OUT/plot_C.log)"
echo "[$(ts)] done"
