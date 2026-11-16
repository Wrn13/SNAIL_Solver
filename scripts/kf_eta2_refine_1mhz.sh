#!/usr/bin/env bash
# 1 MHz refinement of the Kerr-free |eta| = 2.0, 16-level calibration over a delta window,
# reusing every 5 MHz column (scripts/chain_kf_eta2_calib.sh) from cache.
#
#   LO=0.03 HI=0.12 scripts/kf_eta2_refine_1mhz.sh          # delta in GHz, w_p = 1.75 + delta
#   (whole band: LO=-0.25 HI=0.25)
#
# Seeds OUT/pass{A,C}_fine/columns with the 5 MHz columns (home copy, then every box), so
# subharmonic_gate_scan re-reads them (same physics settings -> cache hit; parse_detunings
# makes the 1 MHz grid hit the 5 MHz files), then runs pass A + C at 1 MHz on 4 boxes and
# finalizes. Run detached:  nohup setsid env LO=.. HI=.. scripts/kf_eta2_refine_1mhz.sh > LOG 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
LO=${LO:?set LO (GHz)} HI=${HI:?set HI (GHz)}
N=$(.venv/bin/python -c "print(int(round(($HI - ($LO)) * 1000)) + 1)")
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
OUT=${OUT:-$R/fine1mhz_${LO}_${HI}}
DEV=devices/6Gate4.7SNAIL_kerrfree.json
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"
for p in passA_fine passC_fine; do
    mkdir -p "$OUT/$p/columns"
    cp -n "$R"/{hi,lo,peaks_hi,peaks_lo}/$p/columns/col_* "$OUT/$p/columns/" 2>/dev/null
done
echo "[$(ts)] $OUT: delta $LO..$HI GHz, $N columns; seeded $(ls "$OUT"/passA_fine/columns/*.json 2>/dev/null | wc -l) pass A columns"
cat > "$OUT/README.md" <<EOF
# 1 MHz refinement, Kerr-free |eta| = 2.0, 16 levels: delta $LO..$HI GHz ($N columns)
Seeded with the 5 MHz columns of $R/{hi,lo} (cache hits). Launched $(ts) by
scripts/kf_eta2_refine_1mhz.sh (LO=$LO HI=$HI); per-shard provenance in provenance/.
EOF
scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=kfe2f COLLECT=$OUT scripts/grid.sh launch OUT=$OUT OFFSETS=$LO:$HI:$N PASSES="A C" \
    DEVICE=$DEV LEVELS=16 ETA=2.0 scripts/run_kerrfree_1mhz.sh || exit 1
NAME=kfe2f COLLECT=$OUT POLL=600 scripts/grid.sh wait
OUT=$OUT DEVICE=$DEV scripts/finalize_5mhz_fine.sh
echo "[$(ts)] done"
