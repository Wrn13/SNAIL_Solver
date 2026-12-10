#!/usr/bin/env bash
# Pass C (chirp + fixed subharm-leak DRAG) for the Kerr-free |eta| = 2.0, 16-level run, on the
# band BETWEEN the A |1>->|2> two-pump subharmonic (w_p = 1.690 GHz) and the A |0>->|1> one
# (w_a/2 = 1.75 GHz): every lo (5 MHz) and peaks_lo (1 MHz) column with 1.69 <= w_p < 1.75 GHz.
# These were left pass A only by scripts/kf_eta2_lo_passC.sh (w_p < 1.69) and hi (w_p >= 1.75);
# the user asked for them 2026-12-01.
#
# Plus one CONTROL column, w_p = 1.685 GHz (delta = -0.065), already done in lo_passC on
# 2026-11-10: it checks that today's code reproduces that run before the new columns are merged.
#
# Same recipe as kf_eta2_lo_passC.sh: seed OUT/passA_fine/columns with the lo / peaks_lo pass A
# columns (chevrons replayed, not re-measured), copy OUT to every box, run
# scripts/run_kerrfree_1mhz.sh -> run_1mhz_wide.sh unchanged with PASSES=C. Boxes 05 / 06 / 07
# (08 excluded); no `grid.sh sync` -- the boxes already carry the current solver code, and a
# GPU sweep (q12_g4_sweep) is running on them.
#   nohup setsid scripts/kf_eta2_mid_passC.sh > results/logs/kf_eta2_mid_passC.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
OUT=$R/mid_passC
DEV=devices/6Gate4.7SNAIL_kerrfree.json
CONTROL=-0.065
hosts=()
for n in 05 06 07; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"

OFFS=$(.venv/bin/python - "$R/peaks_lo_offsets.txt" "$CONTROL" <<'EOF'
import sys
import numpy as np
lo = np.round(np.linspace(-0.25, -0.005, 50), 6)
pk = np.array([float(x) for x in open(sys.argv[1]).read().strip().split(",")])
d = np.unique(np.round(np.concatenate([lo, pk]), 6))
wp = 1.75 + d
keep = d[(wp >= 1.69 - 1e-9) & (wp < 1.75 - 1e-9)]
keep = np.concatenate([[float(sys.argv[2])], keep])
print(",".join(f"{x:g}" for x in keep))
EOF
)
N=$(tr ',' '\n' <<<"$OFFS" | wc -l)
echo "[$(ts)] $N columns (incl. control $CONTROL): $OFFS"
[[ -e "$OUT" ]] && { echo "$OUT exists -- not overwriting" >&2; exit 1; }
mkdir -p "$OUT/passA_fine/columns" "$OUT/passC_fine"
cp -n "$R"/{lo,peaks_lo}/passA_fine/columns/col_* "$OUT/passA_fine/columns/" 2>/dev/null
echo "[$(ts)] seeded $(ls "$OUT"/passA_fine/columns/*_rabi.npz | wc -l) pass A chevrons"
cat > "$OUT/README.md" <<EOF
# Pass C between the A |1>->|2> and |0>->|1> subharmonics (1.69 <= w_p < 1.75 GHz)
Kerr-free |eta| = 2.0, 16 levels. $N columns: lo 5 MHz + peaks_lo 1 MHz in 1.69-1.75 GHz, plus the
control column delta = $CONTROL (w_p = 1.685 GHz, also in ../lo_passC from 2026-11-10; compare
before merging). Pass C only, replaying the pass A chevrons of $R/{lo,peaks_lo}.
Launched $(ts) by scripts/kf_eta2_mid_passC.sh on ${hosts[*]}; per-shard provenance in provenance/.
Offsets: $OFFS
EOF
scripts/grid.sh check || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=kfe2m COLLECT=$OUT scripts/grid.sh launch OUT=$OUT OFFSETS="$OFFS" PASSES=C \
    WORKERS=15 JOBS=4 DEVICE=$DEV LEVELS=16 ETA=2.0 scripts/run_kerrfree_1mhz.sh || exit 1
NAME=kfe2m COLLECT=$OUT POLL=600 scripts/grid.sh wait
.venv/bin/python scripts/calib_gate_check.py "$OUT/passC_fine"
echo "[$(ts)] done"
