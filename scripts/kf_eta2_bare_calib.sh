#!/usr/bin/env bash
# Independently calibrated BARE (no chirp, no DRAG) baseline for the Kerr-free |eta| = 2.0,
# 16-level run: every pass A column (hi, lo, peaks_hi, peaks_lo; 1.50-2.00 GHz), carrier
# offset + length re-fitted for the un-chirped pulse (scripts/calibrate_bare.py). Replaces
# the "chirp removed" ablation as the baseline; requested 2026-12-07.
# Boxes 05 / 06 / 07 (08 excluded). Only scripts/calibrate_bare.py is pushed (new file;
# nothing a running scan imports changes).
#   nohup setsid scripts/kf_eta2_bare_calib.sh > results/logs/kf_eta2_bare_calib.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
OUT=$R/bare_calib
DEV=devices/6Gate4.7SNAIL_kerrfree.json
WORKERS=${WORKERS:-71}
hosts=()
for n in 05 06 07; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"
[[ -e "$OUT" ]] && { echo "$OUT exists -- not overwriting" >&2; exit 1; }
.venv/bin/python scripts/calibrate_bare.py prepare "$R" "$OUT" || exit 1
cat > "$OUT/README.md" <<EOR
# Calibrated bare (un-chirped) baseline, |eta| = 2.0, 16 levels
Every pass A column of $R (hi, lo, peaks_hi, peaks_lo): the bare pulse's own carrier offset
and length, fitted on swap probability at fixed peak |eta| (scripts/calibrate_bare.py; method
in its docstring). Pass A's \`flat\` entry is only the chirped operating point with the chirp
removed; this is the fair no-chirp baseline. Each column first replays pass A's flat ablation
and is refused unless it reproduces the stored transfer to 2e-3.
Launched $(ts) by scripts/kf_eta2_bare_calib.sh on ${hosts[*]}, $WORKERS workers per box;
per-shard provenance in provenance/.
EOR
scripts/grid.sh check || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -a scripts/calibrate_bare.py "$h:$PWD/scripts/" || exit 1
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=kfe2b COLLECT=$OUT scripts/grid.sh launch \
    "scripts/provenance.sh $OUT"' s${SHARD}of${NSHARDS}_$(hostname -s) -- "calibrate_bare.py run '"$OUT"' --shard $SHARD/$NSHARDS" && .venv/bin/python scripts/calibrate_bare.py run '"$OUT"' --shard $SHARD/$NSHARDS --workers '"$WORKERS --device $DEV" || exit 1
NAME=kfe2b COLLECT=$OUT POLL=600 scripts/grid.sh wait
n=$(ls "$OUT"/columns/col_*.json | wc -l)
ok=$(grep -l '"ok": true' "$OUT"/columns/col_*.json | wc -l)
echo "[$(ts)] collected $n columns, $ok ok (jobs: $(.venv/bin/python -c "import json;print(len(json.load(open('$OUT/jobs.json'))['jobs']))"))"
.venv/bin/python scripts/plot_kf_eta2_live.py "$R"
echo "[$(ts)] done"
