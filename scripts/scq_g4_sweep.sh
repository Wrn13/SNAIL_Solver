#!/usr/bin/env bash
# g4 x w_p leakage maps on the scqubits-transmon coupler (2026-12-09, user request).
#   H = sum_i H_T,i (scqubits, full cosine) + w_s s+s + g3 Phi_S^3 + g4 Phi_S^4 + sum_i g_i n_i P_s
#   (snail_solver/scqubits_coupler.py; bare basis, fixed physical coupling, exact pump displacement,
#    flux-gauge direct transmon drive). Runner: scripts/leak_sweep_scq_gpu.py.
# Same devices and pulse as results/g4_scan/kf_g4_scan_eta2_2026-11-10 and its TQ rerun
# (results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12): |eta| 2, 16 coupler levels, uncalibrated sin^3 at
# the nominal pump. Transmon levels TRANSMON_LEVELS (default 5; 3 is O(1) wrong at |eta| 2).
# Qubit B 3.56..6.00 GHz (w_p = w_b - w_a, branch above). Transmons are fixed-frequency (each w_p is a
# separate device), the SNAIL flux is constant, and the pump is a microwave drive on the SNAIL.
# Stages (STAGES, default "A"):
#   A  coarse: g4 every 0.1 MHz (+ 3.54) x w_p every 10 MHz
#   B  fill:   every g4 folder (0.05 MHz) x w_p every 1 MHz (done points skipped). About 20x the TQ
#              cost per point at 5 transmon levels, so run it only after A's timing has been checked.
# Points whose dressed states cannot be identified (qubit B near the 4.7 GHz coupler, the |11>-|02>
# collision) are dropped before launch and listed in jobs_<stage>_skipped.json.
# Remote boxes get scqubits by pushing the local venv (SYNC_VENV=1) when it is missing.
#   [WAIT_PIDS=...] [STAGES="A B"] [SLOTS="host:dev:shares ..."] \
#       nohup setsid scripts/scq_g4_sweep.sh > results/logs/scq_g4_sweep.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_scq_eta2_$(date +%F)}
CUR=${CUR:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
TQ=${TQ:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12}
ETA=${ETA:-2.0} LEVELS=${LEVELS:-16} CR=${CR:-0.3} BATCH=${BATCH:-32}
QB_LO=${QB_LO:-3.560} QB_HI=${QB_HI:-6.000}
TRANSMON_LEVELS=${TRANSMON_LEVELS:-5} STAGES=${STAGES:-A}
DEF_SLOTS="lcs-akj-05.syr.edu:0:11 $(hostname):0:11 lcs-akj-07.syr.edu:0:11"
read -r -a SLOTS <<< "${SLOTS:-$DEF_SLOTS}"
mkdir -p "$OUT/logs" "$OUT/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done

# ---- devices, pre-validation, jobs -------------------------------------------------------------
echo "[$(ts)] building devices and pre-validating"
PYTHONWARNINGS=ignore .venv/bin/python - "$OUT" "$CUR" "$ETA" "$LEVELS" "$QB_LO" "$QB_HI" \
    "$TRANSMON_LEVELS" "${SCQ_COUPLING:-fixed_g}" "${SCQ_EXCHANGE_MHZ:-}" "$STAGES" <<'EOF' || exit 1
import glob, json, os, sys
from joblib import Parallel, delayed
out, cur, eta, levels, qb_lo, qb_hi, tlev, coupling, exch, stages = sys.argv[1:]
eta, levels, tlev = float(eta), int(levels), int(tlev)
g4v = lambda d: float(d.rsplit("_", 1)[1].replace("p", "."))
dirs = sorted(glob.glob(os.path.join(cur, "g4_*")), key=g4v)
sys.path.insert(0, "scripts")
import leak_sweep_scq_gpu as R

def wp_grid(step):
    w_a = 3.5
    lo, hi = float(qb_lo) - w_a, float(qb_hi) - w_a
    return [round(lo + k * step, 6) for k in range(int(round((hi - lo) / step)) + 1)]

def check(dev, w):
    try:
        R.prepare(dev, w, eta, levels)
        return None
    except Exception as e:                       # noqa: BLE001 - recorded, not hidden
        return f"{type(e).__name__}: {e}"

devs = {}
for d in dirs:
    dd = json.load(open(os.path.join(d, "device.json")))
    if dd["branch"] != "above" or abs(float(dd["device"]["qubit_freqs_GHz"][0]) - 3.5) > 1e-9:
        raise SystemExit(f"{d}: expected branch 'above' with w_a = 3.5")
    dev = dd["device"]
    dev.pop("transmon_quartic", None)
    dev["qubit_levels"] = tlev
    dev["scqubits"] = {"coupling": coupling, "transmon_spec": "dressed", "snail_in_fit": False,
                       "ng": 0.0, "ncut": 31}
    if exch:
        ga, gb = (float(v) for v in exch.split(","))
        dev["scqubits"]["exchange_MHz"] = {"0": ga, "1": gb}
    pdir = os.path.join(out, os.path.basename(d))
    os.makedirs(pdir, exist_ok=True)
    path = os.path.join(pdir, "device.json")
    json.dump(dd, open(path, "w"), indent=1)
    devs[g4v(d)] = (path, pdir)

coarse = lambda g: abs(g * 10 - round(g * 10)) < 1e-6 or abs(g - 3.54) < 1e-9
for st in stages.split():
    sel, step = {"A": (coarse, 0.010), "B": (lambda g: True, 0.001)}[st]
    wps = wp_grid(step)
    todo = [(g, w) for g in sorted(devs) if sel(g) for w in wps]
    errs = Parallel(n_jobs=min(64, os.cpu_count()), batch_size=16)(
        delayed(check)(devs[g][0], w) for g, w in todo)
    ok, skipped = {}, {}
    for (g, w), e in zip(todo, errs):
        if e:
            skipped.setdefault(f"{g:.2f}", {})[f"{w:.3f}"] = e
        else:
            ok.setdefault(g, []).append(w)
    groups = [{"device": devs[g][0], "out": devs[g][1], "wp": ok[g]} for g in sorted(ok)]
    json.dump({"eta": eta, "levels": levels, "groups": groups}, open(os.path.join(out, f"jobs_{st}.json"), "w"))
    json.dump(skipped, open(os.path.join(out, f"jobs_{st}_skipped.json"), "w"), indent=1)
    n = sum(len(v) for v in ok.values())
    print(f"stage {st}: {len(groups)} g4 x {len(wps)} w_p -> {n} points, "
          f"{len(todo) - n} skipped")
EOF

cat > "$OUT/README.md" <<EOR
# g4 x w_p maps, scqubits-transmon coupler ($(date +%F))

Model: \`snail_solver/scqubits_coupler.py\`. Bare basis: scqubits transmons (full cosine, $TRANSMON_LEVELS
levels, dressed-spec calibration), a polynomial SNAIL g3 Phi^3 + g4 Phi^4 on a harmonic 16-level
coupler, and physical charge coupling g_i n_i P_s. Couplings: ${SCQ_COUPLING:-fixed_g}
(exchange g_i = ${SCQ_EXCHANGE_MHZ:-lam_i |w_s - w_i| at the nominal qubits}). The pump is an exact
displacement of the bare coupler with a flux-gauge direct transmon drive.
Runner: \`scripts/leak_sweep_scq_gpu.py --cr $CR\`.

- Devices: \`$CUR/g4_*/device.json\` (Kerr-free family), branch above, |eta| = $ETA, uncalibrated sin^3
  at the nominal pump; t_g = nominal_t_g at the model's own lambda.
- Qubit B $QB_LO..$QB_HI GHz (w_p = w_b - 3.5). Fixed-frequency transmons, constant SNAIL flux.
- Stages run: $STAGES (A = g4 every 0.1 MHz + 3.54 x w_p every 10 MHz; B = every g4 x 1 MHz).
- Points that could not be calibrated: jobs_<stage>_skipped.json.
- Comparison with the TQ model: \`$TQ\` (figs/). Provenance per shard: provenance/.

**Caveat:** F at the nominal pump mostly measures the static Stark detuning. Leakage and
coupler heating are the model-sensitive outputs.
EOR

# ---- remote setup ------------------------------------------------------------------------------
remote=()
for s in "${SLOTS[@]}"; do IFS=: read -r h _ _ <<< "$s"; [[ "$h" != "$(hostname)" ]] && remote+=("$h"); done
mapfile -t remote < <(printf '%s\n' "${remote[@]}" | sort -u | sed '/^$/d')
if (( ${#remote[@]} )); then
    export HOSTS="${remote[*]}"
    need_venv=0
    for h in "${remote[@]}"; do
        ssh "$h" "cd $PWD && .venv/bin/python -c 'import scqubits'" 2> /dev/null || need_venv=1
    done
    if (( need_venv )); then
        echo "[$(ts)] pushing the venv (scqubits) to ${remote[*]}"
        SYNC_VENV=1 scripts/grid.sh sync || exit 1
    else
        scripts/grid.sh sync || exit 1
    fi
    for h in "${remote[@]}"; do
        ssh "$h" "cd $PWD && .venv/bin/python -c 'import scqubits, jax; assert jax.devices()[0].platform == \"gpu\"'" \
            || { echo "scqubits/jax GPU check failed on $h"; exit 1; }
    done
fi

collect() {   # only after every writer of the stage has exited
    for h in "${remote[@]}"; do
        rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
            --exclude='*' "$h:$PWD/$OUT/" "$OUT/" || echo "collect failed: $h"
    done
}

NSH=0; for s in "${SLOTS[@]}"; do IFS=: read -r _ _ w <<< "$s"; NSH=$((NSH + w)); done
for ST in $STAGES; do
    J=$OUT/jobs_$ST.json
    for h in "${remote[@]}"; do
        ssh "$h" "mkdir -p $PWD/$OUT" && rsync -a --exclude='s*gpu.jsonl' "$OUT/" "$h:$PWD/$OUT/" || exit 1
    done
    next=0 sess=()
    for s in "${SLOTS[@]}"; do
        IFS=: read -r h dev w <<< "$s"
        idx=$(seq -s, $next $((next + w - 1))); next=$((next + w))
        tag=${ST}_${h%%.*}_dev$dev
        cmd=".venv/bin/python scripts/leak_sweep_scq_gpu.py --jobs $J --shard $idx/$NSH --batch $BATCH --cr $CR"
        cat > "$OUT/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
scripts/provenance.sh $OUT gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || exit 1
exec $cmd > $OUT/logs/$tag.log 2>&1
EOS
        if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "scqg4_$tag" "bash $OUT/launch/$tag.sh"
        else rsync -a "$OUT/launch/$tag.sh" "$h:$PWD/$OUT/launch/" &&
            ssh "$h" "cd $PWD && tmux new-session -d -s scqg4_$tag 'bash $OUT/launch/$tag.sh'" || exit 1
        fi
        sess+=("$h:scqg4_$tag")
    done
    echo "[$(ts)] stage $ST: ${#sess[@]} GPU jobs launched ($NSH shards)"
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
    echo "[$(ts)] stage $ST rows home: $(cat $OUT/g4_*/s*gpu.jsonl 2> /dev/null | wc -l)" \
         "(jobs: $(python3 -c "import json;print(sum(len(g['wp']) for g in json.load(open('$J'))['groups']))"))"
    .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT" > "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/plot_scq_g4_coarse.py "$OUT" "$TQ" >> "$OUT/plot_$ST.log" 2>&1
    .venv/bin/python scripts/plot_kf_g4_compare.py "$TQ" "$OUT" >> "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: maps + TQ comparison -> $OUT/figs" \
        || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
