#!/usr/bin/env bash
# Ridge chirp with a fitted scale s, (carrier offset, length, s) refined jointly, for every
# chirped pass A column of the Kerr-free |eta| = 2.0, 16-level run (scripts/calibrate_chirp_scale.py;
# needs bare_calib/ finished: its optimum seeds s = 0). The fair counterpart of the calibrated
# bare baseline; requested 2026-12-08. Boxes 05 / 06 / 07 (08 excluded); only the new scripts
# are pushed.
#   nohup setsid scripts/kf_eta2_chirp_scale.sh > results/logs/kf_eta2_chirp_scale.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
OUT=$R/chirp_scale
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
.venv/bin/python scripts/calibrate_chirp_scale.py prepare "$R" "$OUT" || exit 1
cat > "$OUT/README.md" <<EOR
# Ridge chirp with a fitted scale, |eta| = 2.0, 16 levels
Every chirped pass A column of $R (chirp-free columns skipped): pass A's ridge chirp times a
scale s, with carrier offset, length and s refined jointly on swap probability at fixed peak
|eta| (scripts/calibrate_chirp_scale.py; method in its docstring). Seeds run from the
calibrated bare optimum (../bare_calib, s = 0) to pass A's chirped one (s = 1), so the result is
never worse than bare on the objective. Each column first replays pass A's chirped transfer.
Launched $(ts) by scripts/kf_eta2_chirp_scale.sh on ${hosts[*]}, $WORKERS workers per box;
per-shard provenance in provenance/.
EOR
scripts/grid.sh check || exit 1
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -a scripts/calibrate_chirp_scale.py scripts/calibrate_bare.py "$h:$PWD/scripts/" || exit 1
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done
NAME=kfe2s COLLECT=$OUT scripts/grid.sh launch \
    "scripts/provenance.sh $OUT"' s${SHARD}of${NSHARDS}_$(hostname -s) -- "calibrate_chirp_scale.py run '"$OUT"' --shard $SHARD/$NSHARDS" && .venv/bin/python scripts/calibrate_chirp_scale.py run '"$OUT"' --shard $SHARD/$NSHARDS --workers '"$WORKERS --device $DEV" || exit 1
NAME=kfe2s COLLECT=$OUT POLL=600 scripts/grid.sh wait
n=$(ls "$OUT"/columns/col_*.json | wc -l)
ok=$(grep -l '"ok": true' "$OUT"/columns/col_*.json | wc -l)
echo "[$(ts)] collected $n columns, $ok ok (jobs: $(.venv/bin/python -c "import json;print(len(json.load(open('$OUT/jobs.json'))['jobs']))"))"
.venv/bin/python scripts/plot_kf_eta2_live.py "$R"
echo "[$(ts)] done"
