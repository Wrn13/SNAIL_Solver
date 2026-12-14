#!/usr/bin/env bash
# (2026-12-14, user request) Two jobs on the scqubits g4 maps, run in turn on 05/06/07:
#  T  the transmon-quartic (TQ) g4 map extended from w_p 2.0 to 2.5 GHz (qubit B to 6.0 GHz), same
#     devices / pulse / solver as results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12 (|eta| 2, 16 levels,
#     fixed lambda 0.1, 3 transmon levels, leak_sweep_gpu.py --cr 0.3):
#       TA coarse: g4 every 0.1 MHz (+ 3.54) x w_p 2.01..2.50 every 10 MHz
#       TB fill:   all 122 g4 x w_p 2.001..2.500 every 1 MHz (done points skipped)
#  F  the scqubits points pre-validation dropped in kf_g4_scan_scq_eta2_2026-12-10 (fixed g) and
#     kf_g4_scan_scq_lam_eta2_2026-12-11 (fixed lambda), re-validated with the fixed calibration
#     (ScqubitsTransmonCoupler.calibrated alpha_fallback: bare alpha where the dressed |2> is not
#     identifiable or needs an unphysical bare alpha; tolerance 1e-6; degenerate lambda solutions
#     rejected). Rows go into the runs' own g4 folders as s<i>of36gpu.jsonl and carry "alpha_spec".
# Order: TA, F, TB. Then the coarse comparison maps are redrawn with TQ = old + extension.
#   nohup setsid scripts/g4_fix_and_tq_ext.sh > results/logs/g4_fix_and_tq_ext.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
TQ=results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12
EXT=${EXT:-results/g4_scan/kf_g4_scan_tq_eta2_ext2p5_2026-12-14}
FIX=${FIX:-results/g4_scan/kf_g4_scan_scq_fix_2026-12-14}
SCQ_RUNS="results/g4_scan/kf_g4_scan_scq_eta2_2026-12-10 results/g4_scan/kf_g4_scan_scq_lam_eta2_2026-12-11"
SLOTS=("lcs-akj-05.syr.edu:0:12" "$(hostname):0:12" "lcs-akj-07.syr.edu:0:12")
NSH=36
remote=(lcs-akj-05.syr.edu lcs-akj-07.syr.edu)
export HOSTS="${remote[*]}"
mkdir -p "$EXT/logs" "$EXT/launch" "$FIX/logs" "$FIX/launch"

# ---- jobs -------------------------------------------------------------------------------------
python3 - "$TQ" "$EXT" <<'EOF' || exit 1
import glob, json, os, shutil, sys
tq, ext = sys.argv[1:]
g4 = lambda d: float(d.rsplit("_", 1)[1].replace("p", "."))
dirs = sorted(glob.glob(os.path.join(tq, "g4_*")), key=g4)
for d in dirs:
    o = os.path.join(ext, os.path.basename(d)); os.makedirs(o, exist_ok=True)
    shutil.copy(os.path.join(d, "device.json"), os.path.join(o, "device.json"))
full = [round(2.001 + 0.001 * k, 3) for k in range(500)]
coarse = [round(2.01 + 0.01 * k, 3) for k in range(50)]
sel = lambda g: abs(g * 10 - round(g * 10)) < 1e-6 or abs(g - 3.54) < 1e-9
for st, keep, wps in (("TA", sel, coarse), ("TB", lambda g: True, full)):
    groups = [{"device": os.path.join(ext, os.path.basename(d), "device.json"),
               "out": os.path.join(ext, os.path.basename(d)), "wp": wps} for d in dirs if keep(g4(d))]
    json.dump({"eta": 2.0, "levels": 16, "groups": groups}, open(os.path.join(ext, f"jobs_{st}.json"), "w"))
    print(f"{st}: {len(groups)} g4 x {len(wps)} w_p")
EOF

echo "[$(ts)] re-validating the dropped scqubits points"
PYTHONWARNINGS=ignore .venv/bin/python - "$FIX" $SCQ_RUNS <<'EOF' || exit 1
import json, os, sys
from joblib import Parallel, delayed
fix, runs = sys.argv[1], sys.argv[2:]
sys.path.insert(0, "scripts")
import leak_sweep_scq_gpu as R

def check(dev, w):
    try:
        R.prepare(dev, w, 2.0, 16)
        return None
    except Exception as e:                       # noqa: BLE001 - recorded
        return f"{type(e).__name__}: {e}"

groups, still = [], {}
for run in runs:
    sk = json.load(open(os.path.join(run, "jobs_A_skipped.json")))
    todo = [(g, float(w)) for g, d in sk.items() for w in d]
    errs = Parallel(n_jobs=64, batch_size=4)(
        delayed(check)(os.path.join(run, "g4_" + g.replace(".", "p"), "device.json"), w) for g, w in todo)
    ok = {}
    for (g, w), e in zip(todo, errs):
        if e:
            still.setdefault(os.path.basename(run), {}).setdefault(g, {})[f"{w:.3f}"] = e
        else:
            ok.setdefault(g, []).append(w)
    for g in sorted(ok, key=float):
        d = os.path.join(run, "g4_" + g.replace(".", "p"))
        groups.append({"device": os.path.join(d, "device.json"), "out": d, "wp": sorted(ok[g])})
    print(f"{os.path.basename(run)}: {len(todo)} dropped -> {sum(map(len, ok.values()))} now valid")
json.dump({"eta": 2.0, "levels": 16, "groups": groups}, open(os.path.join(fix, "jobs_F.json"), "w"))
json.dump(still, open(os.path.join(fix, "still_skipped.json"), "w"), indent=1)
EOF

cat > "$FIX/README.md" <<EOR
# scqubits g4 maps: re-run of the points pre-validation dropped ($(date +%F))

Runs: $SCQ_RUNS. Calibration fix (src/snail_solver/scqubits_coupler.py, alpha_fallback, default on
in scripts/leak_sweep_scq_gpu.py): where a transmon's dressed |2> is not identifiable (|02>-|11>
collision at qubit B ~3.6 GHz, coupler crossings) or holding its dressed alpha needs a positive bare
alpha (qubit B on the coupler, fixed g), that transmon's alpha is held at its BARE value (fixed
E_J/E_C) and only its dressed f01 is fitted. Rows record "alpha_spec". Residual tolerance 1e-9 -> 1e-6;
lambda solutions with |g| < 10 kHz (degenerate dressed targets) are rejected.
Rows are written into each run's g4 folders as s<i>of36gpu.jsonl (jobs_F.json here); points that are
still not computable (qubit B >= 50% coupler, or exactly degenerate with it) are in still_skipped.json.
EOR
cat > "$EXT/README.md" <<EOR
# TQ g4 map, w_p 2.0-2.5 GHz extension ($(date +%F))

Same devices (copied from $TQ), |eta| 2, 16 coupler levels, uncalibrated sin^3, fixed lambda 0.1,
3 transmon levels, scripts/leak_sweep_gpu.py --cr 0.3. TA: g4 every 0.1 MHz (+3.54) x 10 MHz; TB: all
g4 x 1 MHz (w_p 2.001..2.500). Read together with $TQ. Provenance per shard: provenance/.
EOR

scripts/grid.sh sync || exit 1

run_stage() {   # $1 tag  $2 out dir (launch/logs/provenance)  $3 runner  $4 jobs  $5 batch
    local ST=$1 OUTD=$2 RUN=$3 J=$4 B=$5 next=0 sess=() s h dev w idx tag cmd
    for h in "${remote[@]}"; do
        ssh "$h" "mkdir -p $PWD/$OUTD" && rsync -a --exclude='s*gpu.jsonl' "$OUTD/" "$h:$PWD/$OUTD/" || return 1
    done
    for s in "${SLOTS[@]}"; do
        IFS=: read -r h dev w <<< "$s"
        idx=$(seq -s, $next $((next + w - 1))); next=$((next + w))
        tag=${ST}_${h%%.*}_dev$dev
        cmd=".venv/bin/python $RUN --jobs $J --shard $idx/$NSH --batch $B --cr 0.3"
        cat > "$OUTD/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
scripts/provenance.sh $OUTD gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || exit 1
exec $cmd > $OUTD/logs/$tag.log 2>&1
EOS
        if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "g4fx_$tag" "bash $OUTD/launch/$tag.sh"
        else rsync -a "$OUTD/launch/$tag.sh" "$h:$PWD/$OUTD/launch/" &&
            ssh "$h" "cd $PWD && tmux new-session -d -s g4fx_$tag 'bash $OUTD/launch/$tag.sh'" || return 1
        fi
        sess+=("$h:g4fx_$tag")
    done
    echo "[$(ts)] $ST: ${#sess[@]} GPU jobs launched"
    while :; do
        local left=0 e n
        for e in "${sess[@]}"; do
            h=${e%%:*} n=${e#*:}
            if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
            else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
        done
        echo "[$(ts)] $ST: $left running"
        [[ $left == 0 ]] && break
        sleep 300
    done
}
collect() {   # $@ dirs; only after the writers have exited
    local h d
    for h in "${remote[@]}"; do for d in "$@"; do
        rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
            --exclude='*' "$h:$PWD/$d/" "$d/" || echo "collect failed: $h $d"
    done; done
}
count() {   # rows of shard files s*of36gpu.jsonl for the points in jobs file $1
    python3 - "$1" <<'EOF'
import glob, json, os, sys
J = json.load(open(sys.argv[1])); need = have = 0
for g in J["groups"]:
    want = {round(w, 6) for w in g["wp"]}; need += len(want)
    got = set()
    for f in glob.glob(os.path.join(g["out"], "s*of*.jsonl")):
        for l in open(f):
            try: got.add(round(json.loads(l)["w_p_GHz"], 6))
            except Exception: pass
    have += len(want & got)
print(f"{sys.argv[1]}: {have}/{need} points present")
EOF
}
replot() {
    for r in $SCQ_RUNS; do
        .venv/bin/python scripts/plot_scq_g4_coarse.py "$r" "$TQ,$EXT" > "$r/plot_fix.log" 2>&1 \
            && echo "[$(ts)] replotted $r" || echo "[$(ts)] replot failed: $r/plot_fix.log"
    done
}

run_stage TA "$EXT" scripts/leak_sweep_gpu.py "$EXT/jobs_TA.json" 64 || exit 1
collect "$EXT"; count "$EXT/jobs_TA.json"; replot
run_stage F "$FIX" scripts/leak_sweep_scq_gpu.py "$FIX/jobs_F.json" 32 || exit 1
collect "$FIX" $SCQ_RUNS; count "$FIX/jobs_F.json"; replot
run_stage TB "$EXT" scripts/leak_sweep_gpu.py "$EXT/jobs_TB.json" 64 || exit 1
collect "$EXT"; count "$EXT/jobs_TB.json"; replot
echo "[$(ts)] done"
