#!/usr/bin/env bash
# Exchange-rate map J(w_p, |eta|) + calibration estimate (user request 2026-12-03; see
# scripts/exchange_rate_map.py). CPU only (this box), no GPU slots.
#   OUT=results/studies/exchange_rate_2026-12-03 nohup setsid scripts/exchange_rate_map.sh > results/logs/exchange_rate_map.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:?set OUT}
DEV=${DEV:-results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12/g4_3p54/device.json}
mkdir -p "$OUT/figs"
scripts/provenance.sh "$OUT" exchange_rate_map -- "$0 $*" || exit 1
.venv/bin/python - "$OUT" "$DEV" <<'PY'
import json, os, sys
out, src = sys.argv[1], sys.argv[2]
sys.path.insert(0, "src")
from snail_solver.tune_up import nominal_t_g
d = json.load(open(src))
cfg = dict(d["device"])
t_g0 = float(nominal_t_g(cfg, 2.0))
a0 = json.loads(json.dumps(d)); a0["device"]["anharm_qubit_GHz"] = 0.0; a0["device"]["anharm_spec_GHz"] = 0.0
a0["note"] = f"exchange_rate_map: {src} with the transmon quartic off (alpha = 0)"
p0 = os.path.join(out, "device_alpha0.json"); json.dump(a0, open(p0, "w"), indent=1)
json.dump({"t_g0_ns": t_g0, "devices": {"tq": src, "tq_alpha0": p0}}, open(os.path.join(out, "config.json"), "w"), indent=1)
print(f"t_g0 = {t_g0:.2f} ns")
PY
echo "[$(date '+%F %T')] map start"
.venv/bin/python scripts/exchange_rate_map.py run "$OUT" --wp ${WPS:-0.3:2.0:0.05} --workers ${WORKERS:-8} --threads ${THREADS:-6} || exit 1
.venv/bin/python scripts/exchange_rate_map.py analyze "$OUT" > "$OUT/analyze.log" 2>&1 || { echo analyze failed; exit 1; }
echo "[$(date '+%F %T')] validate"
for M in tq_alpha0 tq; do
    OMP_NUM_THREADS=16 .venv/bin/python scripts/exchange_rate_map.py validate "$OUT" --models $M --wp ${VWPS:-0.85,0.9,1.0,1.05,1.4} 2>&1 | grep -v Warn
done
echo "[$(date '+%F %T')] done"
