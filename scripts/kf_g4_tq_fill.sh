#!/usr/bin/env bash
# Fill stage C for the transmon-quartic g4 x w_p map (2026-11-16). Stage B of kf_g4_tq_gpu.sh
# filtered done points BEFORE the strided shard split, and each box saw only its own stage-A
# rows, so the boxes dealt different partitions: 60,336 points ran twice and 53,594 never ran
# (scripts/leak_sweep_gpu.py now shards first, then skips done points). This runs exactly the
# missing points (jobs_C.json) on the same slots, then redoes the maps and the comparison.
# Its original collect() pulled every shard file from every box and the boxes' stale pushed
# copies overwrote fresh rows (2026-11-16; 05's and 07's rows recovered from those boxes, the
# local box's 14,740 re-run as stage D by scripts/kf_g4_tq_fill_d.sh). Slots, collect (own
# files only, never over a newer local file) and checks now come from scripts/gpu_slots.sh;
# ST selects the stage name (default C).
#   nohup setsid scripts/kf_g4_tq_fill.sh > results/logs/kf_g4_tq_fill.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12}
CUR=${CUR:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
ST=${ST:-C}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done

.venv/bin/python - "$OUT" "$ST" <<'EOF'
import glob, json, os, sys
out, st = sys.argv[1], sys.argv[2]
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
json.dump({"eta": B["eta"], "levels": B["levels"], "groups": groups}, open(os.path.join(out, f"jobs_{st}.json"), "w"))
print(f"stage {st}: {n} missing points in {len(groups)} g4 folders")
EOF

scripts/grid.sh sync || exit 1
for ST in $ST; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1          # no writer on OUT now; remote files start as supersets
    launch_stage "$ST" "$J" kfg4tq || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/g4_*/s*gpu.jsonl"
    .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT" > "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/kf_g4_good_table.py "$OUT" >> "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/plot_kf_g4_compare.py "$CUR" "$OUT" >> "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: maps + comparison -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
