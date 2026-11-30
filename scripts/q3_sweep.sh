#!/usr/bin/env bash
# Three-qubit sweep (user request 2026-11-30): q1 = 3.5 GHz, q2 = 3.8 GHz, q3 swept 3.5 .. 5.5 GHz;
# for every q3 the 13 gate (pair q1-q3, q2 spectator) and the 23 gate (pair q2-q3, q1 spectator).
# Device: the Kerr-free TQ device of the |eta| 2.0 g4 map (g3 60 MHz, g4 3.54 MHz, lambda 0.1 for all
# three qubits, alpha -120 MHz), |eta| 2.0, 16 coupler levels, 3 levels per qubit, uncalibrated sin^3
# pulse, t_g = nominal_t_g = 69.4 ns. Solver: scripts/leak_sweep_3q_gpu.py (spectator = 4th mode in |0>).
#   gate13        a = 3.5, b = q3, spectator 3.8, branch above, w_p = q3 - 3.5
#   gate23_above  a = 3.8, b = q3, spectator 3.5, branch above, w_p = q3 - 3.8   (q3 > 3.8)
#   gate23_below  a = 3.8, b = q3, spectator 3.5, branch below, w_p = 3.8 - q3   (q3 < 3.8)
# w_p >= 10 MHz as in the maps (so q3 within 10 MHz of the pair's fixed qubit is skipped).
# Stage C: q3 every 5 MHz (coarse first pass); stage F: the rest at 1 MHz.
#   WAIT_PIDS=<pid> GPU_EXCLUDE=lcs-akj-08.syr.edu OUT=results/three_qubit/q3_sweep_2026-11-30 \
#       nohup setsid scripts/q3_sweep.sh > results/logs/q3_sweep.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
SRC=${SRC:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12/g4_3p54/device.json}
export SWEEP_SCRIPT=leak_sweep_3q_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-32}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done
scripts/provenance.sh "$OUT" q3_sweep -- "$0 $*" || exit 1

.venv/bin/python - "$OUT" "$SRC" <<'EOF2'
import json, os, sys
out, src = sys.argv[1], sys.argv[2]
base = json.load(open(src))
Q1, Q2, WMIN = 3.5, 3.8, 0.010
def device(name, wa, branch):
    d = json.loads(json.dumps(base))
    d["device"]["qubit_freqs_GHz"] = [wa, wa + 0.2]          # w_b is set per point from w_p
    d["branch"] = branch
    d["note"] = (f"3-qubit sweep (scripts/q3_sweep.sh, 2026-11-30): {name}, qubit a = {wa} GHz, "
                 f"branch {branch}; device = {src} (Kerr-free TQ, g3 60, g4 3.54 MHz)")
    os.makedirs(os.path.join(out, name), exist_ok=True)
    p = os.path.join(out, name, "device.json")
    json.dump(d, open(p, "w"), indent=1)
    return p
groups = {
    "gate13": (device("gate13", Q1, "above"), Q2, "13", lambda w3: w3 - Q1),
    "gate23_above": (device("gate23_above", Q2, "above"), Q1, "23", lambda w3: w3 - Q2),
    "gate23_below": (device("gate23_below", Q2, "below"), Q1, "23", lambda w3: Q2 - w3),
}
w3_all = [round(3.500 + 0.001 * k, 3) for k in range(2001)]           # 3.500 .. 5.500
coarse = [w for k, w in enumerate(w3_all) if k % 5 == 0]
for tag, w3s in (("C", coarse), ("F", [w for w in w3_all if w not in set(coarse)])):
    G = []
    for name, (dev, spec, gate, wp_of) in groups.items():
        wps = sorted({round(wp_of(w), 3) for w in w3s if round(wp_of(w), 3) >= WMIN})
        G.append({"device": dev, "out": os.path.join(out, name), "wp": wps,
                  "spec_GHz": spec, "gate": gate})
        print(f"stage {tag}: {name}: {len(wps)} points (w_p {wps[0]:.3f}..{wps[-1]:.3f})")
    json.dump({"eta": 2.0, "levels": 16, "groups": G}, open(os.path.join(out, f"jobs_{tag}.json"), "w"))
EOF2

scripts/grid.sh sync || exit 1
for ST in C F; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1
    launch_stage "$ST" "$J" "q3_${ST}" || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/gate*/s*gpu.jsonl"
    .venv/bin/python scripts/plot_q3_sweep.py "$OUT" > "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: plots -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
