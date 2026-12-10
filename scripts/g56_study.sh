#!/usr/bin/env bash
# g5/g6 higher-order SNAIL mixing study on the scqubits-transmon coupler (2026-12-09, user request).
#   H = sum_i H_T,i (scqubits) + w_s s+s + g3 Phi^3 + g4 Phi^4 + g5 Phi^5 + g6 Phi^6 + sum_i g_i n_i P_s
#   (snail_solver/scqubits_coupler.py; bare basis, fixed physical coupling, exact pump displacement)
# Kerr-free device (g4 = 3.54 MHz), |eta| = 2, uncalibrated sin^3 at the nominal pump, 16 coupler
# levels, 5 transmon levels (TRANSMON_LEVELS), qubit B 3.56..6.00 GHz at 1 MHz (QB_LO/QB_HI; w_p = w_b - w_a
# on branch "above"). One folder per (g5, g6) point; the baseline 0:0 always runs.
# Transmons are fixed-frequency (each qubit-B value is a separate device); only the SNAIL is flux-tunable
# and its flux is held constant; the pump is a microwave drive on the SNAIL.
# Points where qubit B is too hybridized with the 4.7 GHz coupler to be identified (fixed g: roughly
# 4.55-4.95 GHz; fixed lambda: only the exact crossing) are skipped and listed in skipped.json.
#
# Couplings: fixed g (one physical device). The exchange coupling is g_i = lam_i |w_s - w_i| at the
# device's nominal qubit frequencies (3.5 / 3.7 GHz), unless SCQ_EXCHANGE_MHZ="g_a,g_b" is given.
# lambda then follows the qubit as config_at_wp moves it (branch "above": w_b = w_a + w_p).
# SCQ_COUPLING=lambda instead holds lambda = lam_a/lam_b (0.1) at every point and solves g per point
# (design sweep; t_g matches the fixed-lambda TQ runs). SCQ_SNAIL_IN_FIT=1 calibrates on the full static H
# (lambda = 0.1 exactly with the SNAIL terms on; device numbers then include the SNAIL shifts).
#
#   G56_POINTS="0.2:0 -0.2:0 0:0.02" [SLOTS="host:dev:shares ..."] [WAIT_PIDS=...] \
#       nohup setsid scripts/g56_study.sh > results/logs/g56_study.log 2>&1 &
#
# G56_POINTS (g5:g6 in MHz) is REQUIRED: there is no default grid until the experimental bounds are
# known. Points that cannot be calibrated (dressed states not identifiable) are dropped before
# launch and listed in OUT/skipped.json. Remote slots need scqubits in their venv (checked).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
: "${G56_POINTS:?set G56_POINTS=\"g5:g6 ...\" (MHz); there is no default grid}"
OUT=${OUT:-results/studies/g56_study_$(date +%F)}
BASE=${BASE:-results/g4_scan/kf_g4_scan_eta2_2026-11-10/g4_3p54/device.json}
ETA=${ETA:-2.0} LEVELS=${LEVELS:-16} CR=${CR:-0.3} BATCH=${BATCH:-32}
QB_LO=${QB_LO:-3.560} QB_HI=${QB_HI:-6.000} WP_STEP=${WP_STEP:-0.001}
TRANSMON_LEVELS=${TRANSMON_LEVELS:-5}
read -r -a SLOTS <<< "${SLOTS:-$(hostname):0:1}"
mkdir -p "$OUT/logs" "$OUT/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done

# ---- devices, pre-validation, jobs -------------------------------------------------------------
PYTHONWARNINGS=ignore .venv/bin/python - "$OUT" "$BASE" "$G56_POINTS" "$ETA" "$LEVELS" \
    "$QB_LO" "$QB_HI" "$WP_STEP" "${SCQ_EXCHANGE_MHZ:-}" "${SCQ_COUPLING:-fixed_g}" \
    "${SCQ_SNAIL_IN_FIT:-0}" "$TRANSMON_LEVELS" <<'EOF' || exit 1
import json, os, sys
from joblib import Parallel, delayed
out, base, points, eta, levels, qb_lo, qb_hi, step, exch, coupling, snail_fit, tlev = sys.argv[1:]
eta, levels, step, tlev = float(eta), int(levels), float(step), int(tlev)
pts = [(0.0, 0.0)] + [tuple(float(v) for v in p.split(":")) for p in points.split()]
pts = list(dict.fromkeys(pts))
tag = lambda x: f"{x:g}".replace("-", "m").replace(".", "p")
d = json.load(open(base))
w_a = float(d["device"]["qubit_freqs_GHz"][0])
if d["branch"] != "above":
    raise SystemExit("QB_LO/QB_HI assume branch 'above' (w_b = w_a + w_p)")
lo, hi = float(qb_lo) - w_a, float(qb_hi) - w_a          # qubit-B range -> pump range
wps = [round(lo + k * step, 6) for k in range(int(round((hi - lo) / step)) + 1)]
sys.path.insert(0, "scripts")
import leak_sweep_scq_gpu as R

def check(dev, w):
    try:
        R.prepare(dev, w, eta, levels)
        return None
    except Exception as e:                       # noqa: BLE001 - recorded, not hidden
        return f"{type(e).__name__}: {e}"

groups, skipped = [], {}
for g5, g6 in pts:
    pdir = os.path.join(out, f"g5_{tag(g5)}_g6_{tag(g6)}")
    os.makedirs(pdir, exist_ok=True)
    dd = json.loads(json.dumps(d))
    dev = dd["device"]
    dev.pop("transmon_quartic", None)
    dev["qubit_levels"] = tlev
    dev["scqubits"] = {"coupling": coupling, "transmon_spec": "dressed",
                       "snail_in_fit": snail_fit not in ("", "0", "false"),
                       "ng": 0.0, "ncut": 31}
    if exch:
        ga, gb = (float(v) for v in exch.split(","))
        dev["scqubits"]["exchange_MHz"] = {"0": ga, "1": gb}
    dev["g5_GHz"], dev["g6_GHz"] = 1e-3 * g5, 1e-3 * g6
    path = os.path.join(pdir, "device.json")
    json.dump(dd, open(path, "w"), indent=1)
    errs = Parallel(n_jobs=min(32, os.cpu_count()))(delayed(check)(path, w) for w in wps)
    bad = {f"{w:.3f}": e for w, e in zip(wps, errs) if e}
    if bad:
        skipped[os.path.basename(pdir)] = bad
    groups.append({"device": path, "out": pdir, "wp": [w for w, e in zip(wps, errs) if not e]})
    print(f"g5 {g5:g} g6 {g6:g} MHz: {len(groups[-1]['wp'])} w_p ok, {len(bad)} skipped")
json.dump({"eta": eta, "levels": levels, "groups": groups}, open(os.path.join(out, "jobs.json"), "w"))
json.dump(skipped, open(os.path.join(out, "skipped.json"), "w"), indent=1)
open(os.path.join(out, "points.txt"), "w").write(" ".join(f"{a:g}:{b:g}" for a, b in pts) + "\n")
EOF

cat > "$OUT/README.md" <<EOR
# g5/g6 higher-order mixing study ($(date +%F))

Model: \`snail_solver/scqubits_coupler.py\`. Bare basis, scqubits transmons (full cosine) and a
polynomial SNAIL g3..g6 on a harmonic coupler, with physical charge coupling g_i n_i P_s.
The pump is an exact displacement of the bare coupler, including its direct drive of each
transmon, g_i (w_s/w_p) x(t) n_i. Runner: \`scripts/leak_sweep_scq_gpu.py\`.
Couplings: ${SCQ_COUPLING:-fixed_g}. With fixed_g the exchange coupling is
g_i = ${SCQ_EXCHANGE_MHZ:-lam_i |w_s - w_i| at the nominal qubits} (MHz), and lambda follows the
qubit. With lambda, lambda = lam_i is held at every point and g is solved per point (rows record
g_exchange_MHz). t_g = nominal_t_g at the model's own lambda.

- Base device: \`$BASE\` (Kerr-free, g4 = 3.54 MHz), branch above.
- |eta| = $ETA, $LEVELS coupler levels, $TRANSMON_LEVELS transmon levels, uncalibrated sin^3 at the
  nominal pump. The direct transmon drive is in the flux gauge.
- Qubit B $QB_LO..$QB_HI GHz (w_p = w_b - w_a), step $WP_STEP. Fixed-frequency transmons: each qubit-B
  value is a separate device. SNAIL flux held constant. Carrier resolution $CR.
- Points (g5:g6, MHz): $(cat "$OUT/points.txt"). Baseline 0:0 always included.
- Points that could not be calibrated are listed in skipped.json.
- Provenance per shard: provenance/.

**Caveat:** F at the nominal pump mostly measures the static Stark detuning. Leakage and
coupler heating are the model-sensitive outputs.
EOR

# ---- launch ------------------------------------------------------------------------------------
NSH=0; for s in "${SLOTS[@]}"; do IFS=: read -r _ _ w <<< "$s"; NSH=$((NSH + w)); done
remote=()
for s in "${SLOTS[@]}"; do IFS=: read -r h _ _ <<< "$s"; [[ "$h" != "$(hostname)" ]] && remote+=("$h"); done
mapfile -t remote < <(printf '%s\n' "${remote[@]}" | sort -u | sed '/^$/d')
if (( ${#remote[@]} )); then
    export HOSTS="${remote[*]}"
    scripts/grid.sh sync || exit 1
    for h in "${remote[@]}"; do
        ssh "$h" "cd $PWD && .venv/bin/python -c 'import scqubits'" 2> /dev/null \
            || { echo "scqubits missing on $h (copy the venv first)"; exit 1; }
        ssh "$h" "mkdir -p $PWD/$OUT" && rsync -a --exclude='s*gpu.jsonl' "$OUT/" "$h:$PWD/$OUT/" || exit 1
    done
fi
next=0 sess=()
for s in "${SLOTS[@]}"; do
    IFS=: read -r h dev w <<< "$s"
    idx=$(seq -s, $next $((next + w - 1))); next=$((next + w))
    tag=${h%%.*}_dev$dev
    cmd=".venv/bin/python scripts/leak_sweep_scq_gpu.py --jobs $OUT/jobs.json --shard $idx/$NSH --batch $BATCH --cr $CR"
    cat > "$OUT/launch/$tag.sh" <<EOS
#!/usr/bin/env bash
cd $PWD || exit 1
export CUDA_VISIBLE_DEVICES=$dev OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
scripts/provenance.sh $OUT gpu_$tag -- "CUDA_VISIBLE_DEVICES=$dev $cmd" || exit 1
exec $cmd > $OUT/logs/$tag.log 2>&1
EOS
    if [[ "$h" == "$(hostname)" ]]; then tmux new-session -d -s "g56_$tag" "bash $OUT/launch/$tag.sh"
    else rsync -a "$OUT/launch/$tag.sh" "$h:$PWD/$OUT/launch/" &&
        ssh "$h" "cd $PWD && tmux new-session -d -s g56_$tag 'bash $OUT/launch/$tag.sh'" || exit 1
    fi
    sess+=("$h:g56_$tag")
done
echo "[$(ts)] ${#sess[@]} GPU jobs launched ($NSH shards)"
while :; do
    left=0
    for e in "${sess[@]}"; do
        h=${e%%:*} n=${e#*:}
        if [[ "$h" == "$(hostname)" ]]; then tmux has-session -t "$n" 2> /dev/null && left=$((left + 1))
        else ssh "$h" "tmux has-session -t $n 2> /dev/null" && left=$((left + 1)); fi
    done
    echo "[$(ts)] $left running"
    [[ $left == 0 ]] && break
    sleep 600
done
for h in "${remote[@]}"; do   # only after every writer has exited
    rsync -a --include='*/' --include='s*gpu.jsonl' --include='*.log' --include='provenance/***' \
        --exclude='*' "$h:$PWD/$OUT/" "$OUT/" || echo "collect failed: $h"
done
echo "[$(ts)] rows home: $(cat $OUT/g5_*/s*gpu.jsonl 2> /dev/null | wc -l)"
.venv/bin/python scripts/plot_g56_study.py "$OUT" > "$OUT/plot.log" 2>&1 \
    && echo "[$(ts)] plots -> $OUT/figs" || echo "[$(ts)] plots failed ($OUT/plot.log)"
echo "[$(ts)] done"
