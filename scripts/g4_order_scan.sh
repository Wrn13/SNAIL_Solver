#!/usr/bin/env bash
# SNAIL-order g4 scan (user request 2026-12-14): leakage vs (g4, w_p) at |eta| 2.0 for the
# transmon-quartic coupler, comparing g3+g4 vs g3..g5 vs g3..g6 with a few g5 / g6 taken from the
# range of the flux table over the flux-op window (Phi 0.52-0.70: g5 -0.35..0, g6 -0.028..+0.010 MHz).
# SNAIL frequency and g3 fixed at the positive-g3 Kerr-free flux point (Phi 0.5453: 4.2774 GHz,
# g3 47.77 MHz, base device = flux_op run's devices/phi_0p5453); t_g = nominal_t_g(g3, |eta|) = 87.2 ns.
# Models (name:g5_MHz:g6_MHz):
#   g34       0      0        plain TQ (pad 2)
#   g345_a   -0.15   0        mid-window g5
#   g345_b   -0.33   0        g5 at the Kerr-free point / largest |g5|
#   g3456_a  -0.33  -0.028    most negative g6 in the window (Phi 0.52 end)
#   g3456_b  -0.33  +0.010    most positive g6 in the window (Phi ~0.58)
# g4 -1.5..4.5 MHz every 0.5 (covers the table's -1.65..4.71) + each model's own Kerr-free g4.
# Stages: L = 16 vs 24 coupler levels (g34 and g3456_a at g4 -1.5 and Kerr-free, w_p every 100 MHz);
#         C = coarse map, w_p 0.010..2.000 every 10 MHz, 16 levels.
#   [STAGES="L C"] OUT=results/g4_scan/g4_order_scan_tq_kf_eta2_<date> \
#       nohup setsid scripts/g4_order_scan.sh > results/logs/g4_order_scan.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
BASE=${BASE:-results/flux_op/flux_op_tq_g3g6_2026-12-10/devices/phi_0p5453/device.json}
ETA=${ETA:-2.0}
MODELS=${MODELS:-"g34:0:0 g345_a:-0.15:0 g345_b:-0.33:0 g3456_a:-0.33:-0.028 g3456_b:-0.33:0.010"}
G4=${G4:--1.5:4.5:0.5}
STAGES=${STAGES:-"L C"}
LEVELS=${LEVELS:-16}
export GPU_EXCLUDE=${GPU_EXCLUDE-"lcs-akj-05.syr.edu lcs-akj-06 lcs-akj-07.syr.edu"}
export SWEEP_SCRIPT=leak_sweep_snail_gpu.py SWEEP_BATCH=${SWEEP_BATCH:-64}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
scripts/provenance.sh "$OUT" g4_order_scan -- "$0 $*" || exit 1
cp -n "$BASE" "$OUT/base_device.json"
.venv/bin/python scripts/make_g4_order_devices.py --base "$BASE" --out "$OUT/devices" \
    --g4="$G4" --models "$MODELS" || exit 1

jobs() {   # jobs ST LEVELS WP_STEP SUBDIR SELECT(all|levels) -> OUT/jobs_<ST>.json
    .venv/bin/python - "$OUT" "$ETA" "$@" <<'EOF'
import json, os, sys
out, eta, st, levels, step, sub, sel = sys.argv[1:]
step = float(step)
wps = [round(0.010 + step * k, 3) for k in range(int(round((2.000 - 0.010) / step)) + 1)]
rows = json.load(open(os.path.join(out, "devices", "rows.json")))["rows"]
if sel == "levels":
    rows = [r for r in rows if r["model"] in ("g34", "g3456_a")
            and (r["kerr_free_row"] or abs(r["g4_MHz"] + 1.5) < 1e-9)]
groups = [{"device": os.path.join(out, "devices", r["model"], r["tag"], "device.json"),
           "out": os.path.join(out, sub, r["model"], r["tag"]), "wp": wps} for r in rows]
name = os.path.join(out, f"jobs_{st}.json")
json.dump({"eta": float(eta), "levels": int(levels), "groups": groups}, open(name, "w"))
print(f"[{st}] |eta| {eta}, {levels} levels: {len(groups)} rows x {len(wps)} w_p "
      f"= {len(groups) * len(wps)} pts -> {name}")
EOF
}

run() {    # run ST LEVELS WP_STEP SUBDIR SELECT
    local ST=$1 J=$OUT/jobs_$1.json
    jobs "$@" || exit 1
    push_out || exit 1
    launch_stage "$ST" "$J" "g4ord" || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/$4/*/g4_*/s*gpu.jsonl"
}

scripts/grid.sh sync || exit 1
for ST in $STAGES; do
    case $ST in
        L) run L16 16 0.1 levels/N16 levels
           run L24 24 0.1 levels/N24 levels
           .venv/bin/python scripts/plot_g4_order_scan.py "$OUT" --levels-check > "$OUT/levels_check.txt" 2>&1
           cat "$OUT/levels_check.txt" ;;
        C) run C "$LEVELS" 0.01 map all
           .venv/bin/python scripts/plot_g4_order_scan.py "$OUT" > "$OUT/plot_C.log" 2>&1 \
               && echo "[$(ts)] maps -> $OUT/figs" || echo "[$(ts)] plots failed ($OUT/plot_C.log)" ;;
        *) echo "unknown stage $ST"; exit 1 ;;
    esac
done
echo "[$(ts)] done"
