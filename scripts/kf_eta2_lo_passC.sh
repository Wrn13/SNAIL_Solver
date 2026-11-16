#!/usr/bin/env bash
# Pass C (chirp + fixed subharm-leak DRAG) for the Kerr-free |eta| = 2.0, 16-level run, on the
# low band LEFT of the A |1>->|2> two-pump subharmonic (2 w_p = w_a + alpha_a = 3.38 GHz,
# w_p = 1.690 GHz): every lo (5 MHz) and peaks_lo (1 MHz) column with w_p < 1.69 GHz, except
# the 1.55-1.63 GHz w_s/3 coupler-heating band. Requested 2026-11-09 after pass C was seen to
# cut the infidelity 4-7x on the 1.765-1.785 GHz edge of the A subharmonic.
#
# Waits for scripts/chain_kf_eta2_calib.sh to exit (it collects lo / peaks_lo pass A home), then
# seeds OUT/passA_fine/columns with those pass A columns (chevrons replayed, not re-measured),
# copies OUT to every box and runs scripts/run_kerrfree_1mhz.sh -> run_1mhz_wide.sh unchanged
# with PASSES=C. No finalize (finalize_5mhz_fine.sh wants a pass A .h5); the gate check and
# scripts/plot_kf_eta2_live.py read the column JSONs.
#   nohup setsid scripts/kf_eta2_lo_passC.sh > results/logs/kf_eta2_lo_passC.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
OUT=$R/lo_passC
DEV=devices/6Gate4.7SNAIL_kerrfree.json
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"

while pgrep -f chain_kf_eta2_calib.sh >/dev/null; do sleep 600; done
echo "[$(ts)] chain finished; starting pass C on the band left of w_p = 1.69 GHz"

OFFS=$(.venv/bin/python - "$R/peaks_lo_offsets.txt" <<'EOF'
import sys
import numpy as np
lo = np.round(np.linspace(-0.25, -0.005, 50), 6)
pk = np.array([float(x) for x in open(sys.argv[1]).read().strip().split(",")])
d = np.unique(np.round(np.concatenate([lo, pk]), 6))
wp = 1.75 + d
keep = d[(wp < 1.69 - 1e-9) & ~((wp >= 1.55 - 1e-9) & (wp <= 1.63 + 1e-9))]
print(",".join(f"{x:g}" for x in keep))
EOF
)
N=$(tr ',' '\n' <<<"$OFFS" | wc -l)
echo "[$(ts)] $N columns: $OFFS"
mkdir -p "$OUT/passA_fine/columns" "$OUT/passC_fine"
cp -n "$R"/{lo,peaks_lo}/passA_fine/columns/col_* "$OUT/passA_fine/columns/" 2>/dev/null
echo "[$(ts)] seeded $(ls "$OUT"/passA_fine/columns/*_rabi.npz | wc -l) pass A chevrons"
cat > "$OUT/README.md" <<EOF
# Pass C on the low band left of the A |1>->|2> subharmonic (w_p < 1.69 GHz)
Kerr-free |eta| = 2.0, 16 levels. $N columns (lo 5 MHz + peaks_lo 1 MHz, w_p < 1.69 GHz, the
1.55-1.63 GHz coupler-heating band excluded), pass C only, replaying the pass A chevrons of
$R/{lo,peaks_lo} (seeded into passA_fine/columns). Launched $(ts) by scripts/kf_eta2_lo_passC.sh;
per-shard provenance in provenance/. Offsets: $OFFS
EOF
scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=kfe2c COLLECT=$OUT scripts/grid.sh launch OUT=$OUT OFFSETS="$OFFS" PASSES=C \
    WORKERS=15 JOBS=4 DEVICE=$DEV LEVELS=16 ETA=2.0 scripts/run_kerrfree_1mhz.sh || exit 1
NAME=kfe2c COLLECT=$OUT POLL=600 scripts/grid.sh wait
.venv/bin/python scripts/calib_gate_check.py "$OUT/passC_fine"
echo "[$(ts)] done"
