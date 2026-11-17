#!/usr/bin/env bash
# Where does the coupler third-harmonic band (3 w_p ~ w_s) sit at lower pulse amplitude?
# (2026-11-16, user request.) The band in the |eta| = 2 g4 map bends away from the drive-free
# w_s/3 line because the pulse sweeps the Stark-shifted resonance; re-running the same
# uncalibrated sin^3 gate at peak |eta| = 1.0 and 1.5 (t_g = nominal_t_g(eta), so longer gates)
# should move the band back toward the line. Strip: w_p 1.400..1.750 GHz at 1 MHz x g4 0..6 MHz
# every 0.25 (devices of results/g4_scan/kf_g4_scan_eta2_2026-11-10, copied into OUT so the
# remote boxes have them), 16 levels, GPU solver. Slots, collect and checks: scripts/gpu_slots.sh.
# Restartable: a stage whose sessions are alive is waited on, not relaunched.
#   WAIT_PIDS=... nohup setsid scripts/kf_g4_eta_strip.sh > results/logs/kf_g4_eta_strip.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/g4_scan/kf_g4_eta_strip_2026-11-16}
SRC=${SRC:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
source scripts/gpu_slots.sh
mkdir -p "$OUT/logs" "$OUT/launch"
for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 120; done
done

.venv/bin/python - "$OUT" "$SRC" <<'EOF2'
import json, os, shutil, sys
out, src = sys.argv[1], sys.argv[2]
wps = [round(1.400 + 0.001 * k, 3) for k in range(351)]
for tag, eta in (("E10", 1.0), ("E15", 1.5)):
    groups = []
    for k in range(25):                      # job order unchanged from the first launch
        g = f"g4_{0.25 * k:.2f}".replace(".", "p")
        d = os.path.join(out, f"eta{eta:.1f}".replace(".", "p"), g)
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src, g, "device.json"), d)
        groups.append({"device": os.path.join(d, "device.json"), "out": d, "wp": wps})
    json.dump({"eta": eta, "levels": 16, "groups": groups}, open(os.path.join(out, f"jobs_{tag}.json"), "w"))
    print(f"stage {tag}: |eta| = {eta}, {len(groups)} g4 x {len(wps)} w_p")
EOF2

scripts/grid.sh sync || exit 1
for ST in E10 E15; do
    J=$OUT/jobs_$ST.json
    push_out || exit 1
    launch_stage "$ST" "$J" kfg4st || exit 1
    echo "[$(ts)] stage $ST: ${#SESS[@]} GPU slots (live ones kept)"
    wait_stage "$ST"
    check_stage "$ST" "$J" "$OUT/eta*/g4_*/s*gpu.jsonl"
done
.venv/bin/python scripts/plot_kf_g4_eta_strip.py "$OUT" > "$OUT/plot.log" 2>&1 \
    && echo "[$(ts)] figure -> $OUT/figs/eta_strip.png" || echo "[$(ts)] plot failed ($OUT/plot.log)"
echo "[$(ts)] done"
