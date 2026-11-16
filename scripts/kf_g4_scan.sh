#!/usr/bin/env bash
# Queued 2026-11-10 (user request): uncalibrated leakage + transfer sweep vs g4 around the
# Kerr-free point. Waits for the Kerr-free |eta| = 2.0 calibration's last job
# (scripts/kf_eta2_lo_passC.sh) to exit, then runs scripts/leak_sweep.py (unchanged, via
# run_leak_sweep.sh + grid.sh) once per g4:
#
#   g4 = 2.50, 2.55, ..., 4.50 MHz and 3.54 (Kerr-free), everything else = the Kerr-free device
#   (user request 2026-11-10; earlier drafts 3.0-4.0 and 2.0-4.0 never ran). Ran 2026-11-10
#   21:43 -> 11-11 02:33. Extended to 6.00 MHz on 2026-11-11 (user request) with
#     G4S="$(seq -f %.2f 4.55 0.05 6.00 | tr '\n' ' ')" scripts/kf_g4_scan.sh
#   (same OUT; the plots/summary are redrawn over all 72 g4 values at the end)
#   w_p = 1.500..2.000 GHz at 1 MHz (the calibration's range), |eta| = 2.0, 16 coupler levels
#   uncalibrated pulse: sine_power m = 3, t_g = t_g0(2.0) = 69.4 ns, no chirp/DRAG/offset
#
# All 42 g4 jobs run at once, WORKERS=2 per job per box (84 procs on 72 cores, all finish
# together; ~4 h at ~200 s/point). Output: $OUT/g4_<g>/ (device.json, s*of4.jsonl, provenance), $OUT/kerr_table.json,
# $OUT/summary.txt, $OUT/figs/.
#
#   nohup setsid scripts/kf_g4_scan.sh > results/logs/kf_g4_scan.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
G4S=${G4S:-"3.54 $(seq -f %.2f 2.50 0.05 4.50 | tr '\n' ' ')"}
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"

echo "[$(ts)] waiting for kf_eta2_lo_passC.sh to exit"
while pgrep -f "kf_eta2_lo_passC.sh|chain_kf_eta2_calib.sh" > /dev/null; do sleep 300; done
echo "[$(ts)] calibration done; starting g4 scan -> $OUT"

tags=()
for g in $G4S; do tags+=("g4_$(printf '%.2f' "$g" | tr . p)"); done
for t in "${tags[@]}"; do
    [[ -f $OUT/$t/device.json ]] || { echo "missing $OUT/$t/device.json" >&2; exit 1; }
done

scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done

for t in "${tags[@]}"; do
    NAME=kfg4_$t scripts/grid.sh launch OUT=$OUT/$t LEAK_DEVICE=$OUT/$t/device.json \
        WP=1.500:2.000:0.001 ETAS=2 LEVELS=16 WORKERS=${WORKERS:-2} scripts/run_leak_sweep.sh || exit 1
done
for t in "${tags[@]}"; do
    NAME=kfg4_$t COLLECT=$OUT/$t POLL=600 scripts/grid.sh wait \
        || echo "[$(ts)] kfg4_$t: some shard failed (continuing)"
    echo "[$(ts)] $t: $(cat $OUT/$t/s*of4.jsonl 2>/dev/null | wc -l)/501 points"
done

.venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" > "$OUT/plot.log" 2>&1 \
    && echo "[$(ts)] plots -> $OUT/figs" || echo "[$(ts)] plot failed (see $OUT/plot.log)"
echo "[$(ts)] done"
