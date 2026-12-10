#!/usr/bin/env bash
# 1-3 gate vs g4 and q3 (user request 2026-12-02): q1 = 3.5 GHz (a) and q2 = 3.8 GHz (spectator in
# |0>) fixed, q3 = qubit b swept 3.5 .. 5.5 GHz, w_p = q3 - 3.5 (branch above, w_p >= 10 MHz), on the
# g4 grid of the g3 = 60 TQ |eta| 2.0 map (results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12, devices
# copied from its g4_XpYY folders). The g4 = 3.54 row is gate13 of q3_sweep_2026-11-30 (1 MHz there).
# |eta| 2.0, 16 coupler levels, 3 levels per qubit, uncalibrated sin^3, t_g = nominal_t_g.
# Solver: scripts/leak_sweep_3q_gpu.py (batched over w_p, spectator fixed). Same grid as q12_g4_sweep:
#   stage A: g4 every 0.2 MHz + 3.54, q3 every 10 MHz
#   stage B: g4 every 0.1 MHz + 3.54, q3 every 5 MHz, minus stage A
# Q2 (default 3.8) = spectator frequency; STAGES (default "A B") = which stages to run.
#   WAIT_PIDS=<pid> GPU_EXCLUDE=lcs-akj-08.syr.edu OUT=results/three_qubit/q13_g4_sweep_2026-12-02 \
#       nohup setsid scripts/q13_g4_sweep.sh > results/logs/q13_g4_sweep.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
MAP=${MAP:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12}
export SWEEP_SCRIPT=leak_sweep_3q_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-32}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done
scripts/provenance.sh "$OUT" q13_g4_sweep -- "$0 $*" || exit 1

.venv/bin/python - "$OUT" "$MAP" "${Q2:-3.8}" <<'EOF2'
import json, os, sys
out, mp = sys.argv[1], sys.argv[2]
Q1, Q2, WMIN = 3.5, float(sys.argv[3]), 0.010
def device(g4):
    name = f"g4_{g4:.2f}".replace(".", "p")
    src = os.path.join(mp, name, "device.json")
    d = json.load(open(src))
    assert abs(d["device"]["g4_GHz"] * 1e3 - g4) < 1e-6, src
    d["device"]["qubit_freqs_GHz"] = [Q1, Q1 + 0.2]        # w_b = q3 is set per point from w_p
    d["branch"] = "above"
    d["note"] = (f"1-3 gate g4 sweep (scripts/q13_g4_sweep.sh, 2026-12-02): q1 = {Q1} (a), q3 = b, "
                 f"q2 = {Q2} spectator; device = {src}")
    os.makedirs(os.path.join(out, name), exist_ok=True)
    p = os.path.join(out, name, "device.json")
    json.dump(d, open(p, "w"), indent=1)
    return name, p
g4_all = sorted({round(0.1 * k, 2) for k in range(61)} | {3.54})
g4_A = sorted({round(0.2 * k, 2) for k in range(31)} | {3.54})
q_all = [round(3.500 + 0.005 * k, 3) for k in range(401)]
q_A = q_all[::2]
wp = lambda qs: [round(q - Q1, 3) for q in qs if round(q - Q1, 3) >= WMIN]
devs = {g: device(g) for g in g4_all}
for tag in ("A", "B"):
    G, n = [], 0
    for g in g4_all:
        if tag == "A":
            qs = q_A if g in g4_A else []
        else:
            qs = [q for q in q_all if not (g in g4_A and q in set(q_A))]
        w = wp(qs)
        if not w:
            continue
        name, p = devs[g]
        G.append({"device": p, "out": os.path.join(out, name), "wp": w, "spec_GHz": Q2, "gate": "13"})
        n += len(w)
    print(f"stage {tag}: {len(G)} g4 rows, {n} points")
    json.dump({"eta": 2.0, "levels": 16, "groups": G}, open(os.path.join(out, f"jobs_{tag}.json"), "w"))
EOF2

scripts/grid.sh sync || exit 1
for ST in ${STAGES:-A B}; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1
    launch_stage "$ST" "$J" "q13_${ST}" || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/g4_*/s*gpu.jsonl"
    .venv/bin/python scripts/plot_q13_g4.py "$OUT" --q2 "${Q2:-3.8}" > "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: plots -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
