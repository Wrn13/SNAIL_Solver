#!/usr/bin/env bash
# SNAIL flux operating-point leakage maps (user request 2026-12-10): uncalibrated leakage vs
# (flux bias, w_p) at |eta| 2.0, 2.2 .. 3.0, transmon-quartic model, q1 = 3.5 GHz, branch above
# (q2 = 3.5 + w_p). Every flux row takes the SNAIL from the g_n table
# (snail_freq_gn_a0.31_n2_m1_LjL1.64nH_Llin1.19nH_C177.8fF.csv): coupler_freq = freq_GHz and
# g3, g4, g5, g6, so H = g3 Phi_S^3 + g4 Phi_S^4 + g5 Phi_S^5 + g6 Phi_S^6 + sum_i alpha_i/12 Phi_i^4
# (snail_solver.snail_poly_tq_coupler; runner scripts/leak_sweep_snail_gpu.py). Window around the
# positive-g3 Kerr-free point Phi = 0.5453 (g3 = +47.77 MHz). Rest of the device = the TQ g4-map
# template (lambda 0.1, alpha -120 MHz, 3 qubit levels), 16 coupler levels, sin^3, no chirp/DRAG,
# t_g = nominal_t_g(g3 of the row, |eta|).
# Stages (STAGES, default "L C"):
#   L  levels check: Phi 0.5453 / 0.60 / 0.65, |eta| 3.0, w_p every 100 MHz, 16 vs 24 levels
#   C  coarse: Phi 0.52..0.70 every 0.01 + 0.54534, w_p 0.010..2.000 every 10 MHz, every |eta|
#   F  fill: Phi every 0.002, w_p every 1 MHz (done points skipped) -- ~50x C; only on request
#   [WAIT_PIDS=...] [STAGES="L C"] OUT=results/flux_op/flux_op_tq_g3g6_<date> \
#       nohup setsid scripts/flux_op_sweep.sh > results/logs/flux_op_sweep.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
TABLE=${TABLE:-snail_freq_gn_a0.31_n2_m1_LjL1.64nH_Llin1.19nH_C177.8fF.csv}
TEMPLATE=${TEMPLATE:-results/g4_scan/kf_g4_scan_tq_g3_100_eta2_2026-11-30/template_device.json}
ETAS=${ETAS:-"2.0 2.2 2.4 2.6 2.8 3.0"}
KF=${KF:-0.54534}
STAGES=${STAGES:-"L C"}
LEVELS=${LEVELS:-16}
export GPU_EXCLUDE=${GPU_EXCLUDE-lcs-akj-08.syr.edu}
export SWEEP_SCRIPT=leak_sweep_snail_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-64}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done
scripts/provenance.sh "$OUT" flux_op_sweep -- "$0 $*" || exit 1
cp -n "$TABLE" "$OUT/" 2> /dev/null

# devices: coarse rows, fill rows and the Kerr-free row all live in OUT/devices/phi_*
.venv/bin/python scripts/make_flux_devices.py --table "$TABLE" --template "$TEMPLATE" \
    --out "$OUT/devices" --flux 0.52:0.70:0.002 --extra "$KF" || exit 1

jobs() {   # jobs ST ETA LEVELS PHIS(comma) WP_STEP SUBDIR -> writes OUT/jobs_<ST>_<eta>.json
    .venv/bin/python - "$OUT" "$@" <<'EOF'
import json, os, sys
out, st, eta, levels, phis, step, sub = sys.argv[1:]
step = float(step)
wps = [round(0.010 + step * k, 3) for k in range(int(round((2.000 - 0.010) / step)) + 1)]
tag = lambda p: "phi_" + f"{float(p):.4f}".replace(".", "p")
groups = [{"device": os.path.join(out, "devices", tag(p), "device.json"),
           "out": os.path.join(out, sub, "eta_" + eta.replace(".", "p"), tag(p)), "wp": wps}
          for p in phis.split(",")]
for g in groups:
    assert os.path.exists(g["device"]), g["device"]
name = os.path.join(out, f"jobs_{st}_{eta.replace('.', 'p')}.json")
json.dump({"eta": float(eta), "levels": int(levels), "groups": groups}, open(name, "w"))
print(f"[{st}] |eta| {eta}, {levels} levels: {len(groups)} flux rows x {len(wps)} w_p -> {name}")
EOF
}
coarse=$(.venv/bin/python -c "print(','.join(f'{0.52 + 0.01 * k:.2f}' for k in range(19)) + ',$KF')")
fill=$(.venv/bin/python -c "print(','.join(f'{0.52 + 0.002 * k:.3f}' for k in range(91)) + ',$KF')")

run() {    # run ST ETA LEVELS PHIS WP_STEP SUBDIR
    local ST=$1 E=$2 J
    jobs "$@" || exit 1
    J=$OUT/jobs_${ST}_${E/./p}.json
    push_out || exit 1
    launch_stage "${ST}_${E/./p}" "$J" "fluxop" || exit 1
    echo "[$(ts)] stage $ST |eta| $E: ${#SESS[@]} GPU slots"
    wait_stage "${ST}_${E/./p}"
    check_stage "${ST}_${E/./p}" "$J" "$OUT/$6/eta_${E/./p}/phi_*/s*gpu.jsonl"
}

scripts/grid.sh sync || exit 1
for ST in $STAGES; do
    case $ST in
        L) run L 3.0 16 "$KF,0.60,0.65" 0.1 levels/N16
           run L 3.0 24 "$KF,0.60,0.65" 0.1 levels/N24
           .venv/bin/python scripts/plot_flux_op_map.py "$OUT" --levels-check > "$OUT/levels_check.txt" 2>&1
           cat "$OUT/levels_check.txt" ;;
        C) for E in $ETAS; do run C "$E" "$LEVELS" "$coarse" 0.01 map; done ;;
        F) for E in $ETAS; do run F "$E" "$LEVELS" "$fill" 0.001 map; done ;;
        *) echo "unknown stage $ST"; exit 1 ;;
    esac
    .venv/bin/python scripts/plot_flux_op_map.py "$OUT" > "$OUT/plot_$ST.log" 2>&1 \
        && echo "[$(ts)] stage $ST: maps -> $OUT/figs" || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
