#!/usr/bin/env bash
# The full uncalibrated TQ g4 x w_p leakage map with g3 = 100 MHz (user request 2026-11-30), |eta| = 2.0.
# Copy of kf_g4_scan_eta.sh, except the 122 device files are already in OUT (written 2026-11-30): the
# |eta| 2.0 TQ device (results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12) with g3 = 0.1 GHz and the g4 grid
# of the g3 = 60 maps scaled by (100/60)^2 (0 .. 16.67 MHz, 121 rows) plus the Kerr-free g4 = 8.57 MHz
# (kerr_free_g4.py at 24 levels, OUT/kerr_free_g4.json). w_p 0.010..2.000 GHz at 1 MHz, 16 coupler
# levels (checked against 24: <= 8e-8 in leak where leak < 1e-2), t_g = nominal_t_g = 41.7 ns.
# Stage S1: every 5th g4 row (the scaled 0.25-MHz rows) + 8.57; stage S2: the other 96.
#   OUT=results/g4_scan/kf_g4_scan_tq_g3_100_eta2_2026-11-30 nohup setsid scripts/kf_g4_scan_g3.sh \
#       > results/logs/kf_g4_scan_tq_g3_100.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ETA=${ETA:-2.0}
OUT=${OUT:?set OUT}
KFREE=${KFREE:-8.57}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch" "$OUT/figs"
scripts/provenance.sh "$OUT" kf_g4_scan_g3 -- "$0 $*" || exit 1
TG=$(.venv/bin/python - "$OUT" "$ETA" <<'EOF'
import json, sys
sys.path.insert(0, "src")
from snail_solver.tune_up import nominal_t_g
d = json.load(open(sys.argv[1] + "/template_device.json"))["device"]
print(round(nominal_t_g(d, float(sys.argv[2])), 1))
EOF
)
echo "[$(ts)] |eta| = $ETA, t_g = $TG ns, Kerr-free g4 = $KFREE MHz"

.venv/bin/python - "$OUT" "$ETA" <<'EOF2'
import json, os, sys, glob
out, eta = sys.argv[1], float(sys.argv[2])
wps = [round(0.010 + 0.001 * k, 3) for k in range(1991)]          # 0.010 .. 2.000
names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(out, "g4_*")))
assert len(names) == 122, len(names)
scaled = sorted({f"g4_{round(k * 0.05 * 25 / 9, 2):.2f}".replace(".", "p"): k for k in range(121)}.items())
coarse = {n for n, k in scaled if k % 5 == 0} | {"g4_8p57"}
assert len(coarse) == 26, len(coarse)
for tag, sel in (("S1", [n for n in names if n in coarse]), ("S2", [n for n in names if n not in coarse])):
    groups = [{"device": os.path.join(out, n, "device.json"), "out": os.path.join(out, n), "wp": wps}
              for n in sel]
    json.dump({"eta": eta, "levels": 16, "groups": groups}, open(os.path.join(out, f"jobs_{tag}.json"), "w"))
    print(f"stage {tag}: |eta| = {eta}, {len(groups)} g4 x {len(wps)} w_p")
EOF2

# dressed self-Kerr of every device (CPU, while the GPUs run)
.venv/bin/python scripts/kf_g4_kerr_table.py "$OUT" > "$OUT/kerr_table.log" 2>&1 &
KPID=$!

scripts/grid.sh sync || exit 1
for ST in S1 S2; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1
    launch_stage "$ST" "$J" "kfg4g3_${ST}" || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/g4_*/s*gpu.jsonl"
    wait $KPID 2> /dev/null
    export KF_ETA=$ETA KF_TG=$TG KF_KFREE=$KFREE
    { .venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" && .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT"; } \
        > "$OUT/plot_$ST.log" 2>&1 && echo "[$(ts)] stage $ST: maps -> $OUT/figs" \
        || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
