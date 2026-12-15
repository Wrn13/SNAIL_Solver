#!/usr/bin/env bash
# SNAIL-order ablation for the flux operating-point maps (user request 2026-12-10):
# the same grid as scripts/flux_op_sweep.sh stage C, with the SNAIL truncated to
#   g34   g3 Phi^3 + g4 Phi^4                (g5 = g6 = 0; plain TQ model, pad 2)
#   g345  g3 Phi^3 + g4 Phi^4 + g5 Phi^5     (g6 = 0)
# The full g3..g6 model is the main run (OUT/map, on lcs-akj-08). Devices are copies of OUT/devices/phi_*
# with the dropped g_n zeroed; coupler_freq, g3, g4 (and t_g, which depends on g3 only) unchanged.
# Rows: OUT/map_<model>/eta_<e>/phi_<flux>/. Plots: scripts/plot_flux_op_ablation.py.
#   [WAIT_PIDS=...] [MODELS="g34 g345"] OUT=results/flux_op/flux_op_tq_g3g6_2026-12-10 \
#       nohup setsid scripts/flux_op_ablation.sh > results/logs/flux_op_ablation.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
ETAS=${ETAS:-"2.0 2.2 2.4 2.6 2.8 3.0"}
MODELS=${MODELS:-"g34 g345"}
KF=${KF:-0.54534}
LEVELS=${LEVELS:-16}
export GPU_EXCLUDE=${GPU_EXCLUDE-lcs-akj-08.syr.edu}
export SWEEP_SCRIPT=leak_sweep_snail_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-64}
source scripts/gpu_slots.sh
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done
[[ -f "$OUT/devices/flux_rows.json" ]] || { echo "no $OUT/devices (run flux_op_sweep.sh first)"; exit 1; }
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
scripts/provenance.sh "$OUT" flux_op_ablation -- "$0 $*" || exit 1

.venv/bin/python - "$OUT" $MODELS <<'EOF' || exit 1
import glob, json, os, sys
out, models = sys.argv[1], sys.argv[2:]
drop = {"g34": ("g5_GHz", "g6_GHz"), "g345": ("g6_GHz",)}
for m in models:
    n = 0
    for src in sorted(glob.glob(os.path.join(out, "devices", "phi_*", "device.json"))):
        d = json.load(open(src))
        for k in drop[m]:
            d["device"][k] = 0.0
        d["note"] = f"[{m}: {', '.join(drop[m])} set to 0] " + d["note"]
        d["snail_model"] = m
        dst = src.replace(os.sep + "devices" + os.sep, os.sep + f"devices_{m}" + os.sep)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        json.dump(d, open(dst, "w"), indent=1)
        n += 1
    print(f"{m}: {n} devices with {', '.join(drop[m])} = 0 -> {out}/devices_{m}")
EOF

coarse=$(.venv/bin/python -c "print(','.join(f'{0.52 + 0.01 * k:.2f}' for k in range(19)) + ',$KF')")
jobs() {   # jobs MODEL ETA -> OUT/jobs_<model>_<eta>.json
    .venv/bin/python - "$OUT" "$1" "$2" "$LEVELS" "$coarse" <<'EOF'
import json, os, sys
out, m, eta, levels, phis = sys.argv[1:]
wps = [round(0.010 + 0.01 * k, 3) for k in range(200)]          # 0.010 .. 2.000 every 10 MHz
tag = lambda p: "phi_" + f"{float(p):.4f}".replace(".", "p")
groups = [{"device": os.path.join(out, f"devices_{m}", tag(p), "device.json"),
           "out": os.path.join(out, f"map_{m}", "eta_" + eta.replace(".", "p"), tag(p)), "wp": wps}
          for p in phis.split(",")]
for g in groups:
    assert os.path.exists(g["device"]), g["device"]
name = os.path.join(out, f"jobs_{m}_{eta.replace('.', 'p')}.json")
json.dump({"eta": float(eta), "levels": int(levels), "groups": groups}, open(name, "w"))
print(f"[{m}] |eta| {eta}: {len(groups)} flux rows x {len(wps)} w_p -> {name}")
EOF
}

scripts/grid.sh sync || exit 1
for M in $MODELS; do
    for E in $ETAS; do
        ST=${M}_${E/./p}
        jobs "$M" "$E" || exit 1
        J=$OUT/jobs_$ST.json
        push_out || exit 1
        launch_stage "$ST" "$J" "fluxab" || exit 1
        echo "[$(ts)] $M |eta| $E: ${#SESS[@]} GPU slots"
        wait_stage "$ST"
        check_stage "$ST" "$J" "$OUT/map_$M/eta_${E/./p}/phi_*/s*gpu.jsonl"
    done
    .venv/bin/python scripts/plot_flux_op_ablation.py "$OUT" > "$OUT/plot_ablation_$M.log" 2>&1 \
        && echo "[$(ts)] $M done: comparison -> $OUT/figs" || echo "[$(ts)] ablation plot failed ($OUT/plot_ablation_$M.log)"
done
echo "[$(ts)] done"
