#!/usr/bin/env bash
# Take lcs-akj-08 off the |eta| = 3.2 TQ g4 map (stage S2 of scripts/kf_g4_scan_eta.sh) and run its
# unfinished points on 05 / 06 / 07 (user request 2026-11-24).
#
#   nohup setsid scripts/kf_g4_scan_eta3p2_reassign08.sh > results/logs/kf_g4_scan_tq_eta3p2_reassign08.log 2>&1 &
#
# 1. kill 08's seven S2 sessions (shards 33..39 of 40) and wait until their writers have exited
# 2. pull ONLY 08's shard files s33..s39of40gpu.jsonl (writers gone, so nothing live is copied)
# 3. jobs_R08.json = the points of shards 33..39 (strided over the FULL S2 list, as leak_sweep_gpu.py
#    deals them) that have no row in those files
# 4. as each of 05 / 06 / 07 finishes its own S2 session, start shard i/3 of jobs_R08.json there;
#    the GH200s are at 100 % already, so running alongside would not add speed (and 07 has ~6 GB
#    of GPU memory free). Rows go to s<i>of3gpu.jsonl, which the S2 driver's collect() never touches.
# 5. when all three exit: pull each box's own s<i>of3gpu.jsonl, check jobs_S1 + jobs_S2 complete,
#    redraw the maps (the S2 driver will already have drawn an incomplete set and logged INCOMPLETE).
# Only rsync's single files to the remotes: never push_out (it would overwrite live remote shards).
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/g4_scan/kf_g4_scan_tq_eta3p2_2026-11-24
ETA=3.2
TG=$(.venv/bin/python -c "print(round(1.3*106.8376068376/$ETA,1))")
H8=lcs-akj-08.syr.edu
BOXES=(lcs-akj-05.syr.edu "$(hostname)" lcs-akj-07.syr.edu)
PREFIX=kfg4e32
ts() { date '+%F %T'; }
is_local() { [[ "$1" == "$(hostname)" ]]; }
on() { local h=$1; shift; if is_local "$h"; then bash -c "$*"; else ssh "$h" "$*"; fi; }

scripts/provenance.sh "$OUT" reassign08 -- "$0 $*" || exit 1

# ---- 1. stop 08
for k in 0 1 2 3 4 5 6; do
    ssh "$H8" "tmux kill-session -t ${PREFIX}_S2_lcs-akj-08_dev$k 2> /dev/null" \
        && echo "[$(ts)] killed ${PREFIX}_S2_lcs-akj-08_dev$k"
done
while ssh "$H8" "pgrep -f '[l]eak_sweep_gpu.py --jobs $OUT/jobs_S2.json' > /dev/null"; do sleep 5; done
echo "[$(ts)] 08: no S2 writer left"

# ---- 2. pull 08's own files only
inc=(--include='*/')
for k in 33 34 35 36 37 38 39; do inc+=(--include="s${k}of40gpu.jsonl"); done
inc+=(--include='*_lcs-akj-08_dev*')
rsync -a -u "${inc[@]}" --exclude='*' "$H8:$PWD/$OUT/" "$OUT/" || { echo "[$(ts)] pull from 08 failed"; exit 1; }
echo "[$(ts)] pulled 08 shards: $(cat $OUT/g4_*/s3[3-9]of40gpu.jsonl 2> /dev/null | wc -l) rows (S1 + S2)"

# ---- 3. the unfinished part of shards 33..39
.venv/bin/python - "$OUT" <<'EOF' || exit 1
import glob, json, os, sys
out = sys.argv[1]
spec = json.load(open(os.path.join(out, "jobs_S2.json")))
jobs = [(g["device"], g["out"], float(w)) for g in spec["groups"] for w in g["wp"]]
mine = [j for k, j in enumerate(jobs) if k % 40 in range(33, 40)]
done = {}
for o in {j[1] for j in mine}:
    s = set()
    for f in glob.glob(os.path.join(o, "s3[3-9]of40gpu.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                s.add(round(r["w_p_GHz"], 6))
    done[o] = s
left = [j for j in mine if round(j[2], 6) not in done[j[1]]]
groups = {}
for dev, o, w in left:
    groups.setdefault((dev, o), []).append(w)
json.dump({"eta": spec["eta"], "levels": spec["levels"],
           "groups": [{"device": d, "out": o, "wp": w} for (d, o), w in groups.items()]},
          open(os.path.join(out, "jobs_R08.json"), "w"))
print(f"08 share {len(mine)} points, done {len(mine) - len(left)}, left {len(left)} -> jobs_R08.json")
EOF
J=$OUT/jobs_R08.json

# ---- 4. one R08 shard per box, started when that box's S2 session ends
start_when_free() {
    local h=$1 i=$2 tag n cmd
    tag=R08_${h%%.*}_dev0
    n=${PREFIX}_$tag
    while on "$h" "tmux has-session -t ${PREFIX}_S2_${h%%.*}_dev0 2> /dev/null"; do sleep 300; done
    echo "[$(ts)] ${h%%.*}: S2 session finished, starting $n (shard $i/3)"
    cmd=".venv/bin/python scripts/leak_sweep_gpu.py --jobs $J --shard $i/3 --batch 64 --cr 0.3"
    cat > "$OUT/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
scripts/provenance.sh $OUT gpu_$tag -- "CUDA_VISIBLE_DEVICES=0 $cmd" || exit 1
exec $cmd > $OUT/logs/$tag.log 2>&1
EOS
    if ! is_local "$h"; then
        rsync -a "$J" "$h:$PWD/$OUT/" && rsync -a "$OUT/launch/$tag.sh" "$h:$PWD/$OUT/launch/" || return 1
    fi
    on "$h" "cd $PWD && tmux new-session -d -s $n 'bash $OUT/launch/$tag.sh'" || return 1
    sleep 60
    while on "$h" "tmux has-session -t $n 2> /dev/null"; do sleep 300; done
    echo "[$(ts)] ${h%%.*}: $n finished"
}
pids=()
for i in 0 1 2; do start_when_free "${BOXES[$i]}" "$i" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || echo "[$(ts)] a box failed to run its R08 shard"; done

# ---- 5. collect each box's own R08 file, check, redraw
for i in 0 2; do
    h=${BOXES[$i]}
    rsync -a -u --include='*/' --include="s${i}of3gpu.jsonl" --include="*R08_${h%%.*}_dev0*" \
        --exclude='*' "$h:$PWD/$OUT/" "$OUT/" || echo "[$(ts)] collect failed: $h"
done
ok=1
for ST in R08 S2 S1; do
    .venv/bin/python scripts/check_jobs_complete.py "$OUT/jobs_$ST.json" | head -3
    .venv/bin/python scripts/check_jobs_complete.py "$OUT/jobs_$ST.json" > /dev/null || ok=0
done
export KF_ETA=$ETA KF_TG=$TG
{ .venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" && .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT"; } \
    > "$OUT/plot_R08.log" 2>&1 && echo "[$(ts)] maps -> $OUT/figs" || echo "[$(ts)] plots failed ($OUT/plot_R08.log)"
[[ $ok == 1 ]] && echo "[$(ts)] done (complete)" || echo "[$(ts)] done but INCOMPLETE"
