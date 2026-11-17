#!/usr/bin/env bash
# The full uncalibrated g4 x w_p leakage map at peak |eta| = 1.3 (2026-11-16, user request:
# "run the same uncalibrated leakage sweep across the full range but at eta = 1.3").
# Same grid, devices and pulse as results/g4_scan/kf_g4_scan_eta2_2026-11-10 (w_p 0.010..2.000 GHz
# at 1 MHz x 122 g4 values 0..6 MHz every 0.05 plus 3.54, 16 coupler levels, sin^3, no chirp,
# no DRAG) except |eta| = 1.3, t_g = nominal_t_g(1.3) = 106.8 ns. GPU solver (leak_sweep_gpu.py).
# Stage S1: g4 every 0.25 plus 3.54 (26 rows, a coarse map first); stage S2: the other 96 rows.
#   WAIT_PIDS=... nohup setsid scripts/kf_g4_scan_eta1p3.sh > results/logs/kf_g4_scan_eta1p3.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta1p3_2026-11-16}
SRC=${SRC:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
source scripts/gpu_slots.sh       # slots, push_out, launch_stage, wait_stage, collect, check_stage
mkdir -p "$OUT/logs" "$OUT/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done

.venv/bin/python - "$OUT" "$SRC" <<'EOF2'
import json, os, shutil, sys, glob
out, src = sys.argv[1], sys.argv[2]
wps = [round(0.010 + 0.001 * k, 3) for k in range(1991)]          # 0.010 .. 2.000
names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(src, "g4_*")))
assert len(names) == 122, len(names)
shutil.copy(os.path.join(src, "kerr_table.json"), out)
os.makedirs(os.path.join(out, "figs"), exist_ok=True)
for f in ("first_order_spectra.pkl",):        # static (|eta| -> 0) spectra, same devices
    if os.path.exists(os.path.join(src, "figs", f)):
        shutil.copy(os.path.join(src, "figs", f), os.path.join(out, "figs", f))
coarse = lambda n: (round(float(n[3:].replace("p", ".")) * 4, 6) % 1 == 0) or n == "g4_3p54"
for tag, sel in (("S1", [n for n in names if coarse(n)]), ("S2", [n for n in names if not coarse(n)])):
    groups = []
    for n in sel:
        d = os.path.join(out, n)
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src, n, "device.json"), d)
        groups.append({"device": os.path.join(d, "device.json"), "out": d, "wp": wps})
    json.dump({"eta": 1.3, "levels": 16, "groups": groups}, open(os.path.join(out, f"jobs_{tag}.json"), "w"))
    print(f"stage {tag}: |eta| = 1.3, {len(groups)} g4 x {len(wps)} w_p")
EOF2

scripts/grid.sh sync || exit 1
for ST in S1 S2; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1
    launch_stage "$ST" "$J" kfg4e13 || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/g4_*/s*gpu.jsonl"
    export KF_ETA=1.3 KF_TG=106.8
    { .venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" && .venv/bin/python scripts/plot_kf_g4_valid.py "$OUT"; } \
        > "$OUT/plot_$ST.log" 2>&1 && echo "[$(ts)] stage $ST: maps -> $OUT/figs" \
        || echo "[$(ts)] stage $ST plots failed ($OUT/plot_$ST.log)"
done
echo "[$(ts)] done"
