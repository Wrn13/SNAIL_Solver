#!/usr/bin/env bash
# 1-2 gate vs g4 and the spectator q3 (user request 2026-12-01, follow-up to scripts/q3_sweep.sh):
# pair q1 = 3.5, q2 = 3.8 GHz (w_p = 0.3, branch above), q3 = spectator in |0> swept 3.5 .. 5.5 GHz,
# on the g4 grid of the g3 = 60 TQ |eta| 2.0 map (results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12,
# devices copied from its g4_XpYY folders). |eta| 2.0, 16 coupler levels, 3 levels per qubit,
# uncalibrated sin^3, t_g = nominal_t_g. Solver: scripts/leak_sweep_3q_spec_gpu.py.
#   stage A: g4 every 0.2 MHz + Kerr-free 3.54, q3 every 10 MHz   (32 x 201 = 6432 points)
#   stage B: g4 every 0.1 MHz + 3.54, q3 every 5 MHz, minus stage A (18430 points)
# WP (default 0.3) = pump = q2 - q1; STAGES (default "A B") = which stages to run.
#   GPU_EXCLUDE=lcs-akj-08.syr.edu OUT=results/three_qubit/q12_g4_sweep_2026-12-01 \
#       nohup setsid scripts/q12_g4_sweep.sh > results/logs/q12_g4_sweep.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
MAP=${MAP:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12}
export SWEEP_SCRIPT=leak_sweep_3q_spec_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-32}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
scripts/provenance.sh "$OUT" q12_g4_sweep -- "$0 $*" || exit 1

.venv/bin/python - "$OUT" "$MAP" "${WP:-0.3}" <<'EOF2'
import json, os, sys
out, mp = sys.argv[1], sys.argv[2]
Q1, WP = 3.5, float(sys.argv[3])
def device(g4):
    name = f"g4_{g4:.2f}".replace(".", "p")
    src = os.path.join(mp, name, "device.json")
    d = json.load(open(src))
    assert abs(d["device"]["g4_GHz"] * 1e3 - g4) < 1e-6, src
    d["device"]["qubit_freqs_GHz"] = [Q1, Q1 + WP]
    d["branch"] = "above"
    d["note"] = (f"1-2 gate spectator sweep (scripts/q12_g4_sweep.sh, 2026-12-01): q1 = {Q1}, "
                 f"q2 = {Q1 + WP} GHz, w_p = {WP}, q3 = spectator; device = {src}")
    os.makedirs(os.path.join(out, name), exist_ok=True)
    p = os.path.join(out, name, "device.json")
    json.dump(d, open(p, "w"), indent=1)
    return name, p
g4_all = sorted({round(0.1 * k, 2) for k in range(61)} | {3.54})
g4_A = sorted({round(0.2 * k, 2) for k in range(31)} | {3.54})
q_all = [round(3.500 + 0.005 * k, 3) for k in range(401)]          # 3.500 .. 5.500
q_A = q_all[::2]                                                    # every 10 MHz
devs = {g: device(g) for g in g4_all}
for tag in ("A", "B"):
    G, n = [], 0
    for g in g4_all:
        qs = q_A if (tag == "A" and g in g4_A) else [] if tag == "A" else \
             [q for q in q_all if not (g in g4_A and q in set(q_A))]
        if not qs:
            continue
        name, p = devs[g]
        G.append({"device": p, "out": os.path.join(out, name), "wp": WP, "spec": qs, "gate": "12"})
        n += len(qs)
    print(f"stage {tag}: {len(G)} g4 rows, {n} points")
    json.dump({"eta": 2.0, "levels": 16, "groups": G}, open(os.path.join(out, f"jobs_{tag}.json"), "w"))
EOF2

scripts/grid.sh sync || exit 1
for ST in ${STAGES:-A B}; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1
    launch_stage "$ST" "$J" "q12_${ST}" || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    collect
    echo "[$(ts)] stage $ST rows home: $(cat $OUT/g4_*/s*gpu.jsonl 2> /dev/null | wc -l)"
    .venv/bin/python scripts/leak_sweep_3q_spec_gpu.py --check "$J" | head -3
    .venv/bin/python scripts/plot_q12_g4.py "$OUT" --wp "${WP:-0.3}" > "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: plots -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
