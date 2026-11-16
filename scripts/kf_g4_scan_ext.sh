#!/usr/bin/env bash
# Extensions of the uncalibrated g4 scan (scripts/kf_g4_scan.sh; that driver is left untouched
# because one copy of it is running). Same model, pulse and leak_sweep.py call; only the g4
# list, the w_p range and where the rows go are parameters (2026-11-11, user requests):
#
#   g4 down to 0 MHz, calibration band:
#     G4S="$(seq -f %.2f 0.00 0.05 2.45 | tr '\n' ' ')" TAG=kfg4 WORKERS=2 \
#         scripts/kf_g4_scan_ext.sh                   # -> $OUT/g4_<g>/
#   w_p down to 10 MHz (0.010..1.499 GHz) for every g4, queued behind the band runs:
#     WP=0.010:1.499:0.001 SUB=lowwp TAG=kfg4lo WORKERS=1 WAIT_PIDS="..." \
#         scripts/kf_g4_scan_ext.sh                   # -> $OUT/lowwp/g4_<g>/
#
# Every job reads $OUT/g4_<g>/device.json. WAIT_PIDS: local pids to wait for first.
# Ends by redrawing scripts/plot_kf_g4_scan.py over everything in $OUT (both w_p ranges).
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
OUT=${OUT:-results/g4_scan/kf_g4_scan_eta2_2026-11-10}
WP=${WP:-1.500:2.000:0.001}
SUB=${SUB:-}
TAG=${TAG:-kfg4}
WORKERS=${WORKERS:-2}
G4S=${G4S:-$(ls -d $OUT/g4_* | sed 's|.*/g4_||; s|p|.|' | sort -n | tr '\n' ' ')}
NPTS=$(python3 -c "
lo, hi, st = map(float, '$WP'.split(':')); print(int(round((hi - lo) / st)) + 1)")
hosts=()
for n in 05 06 07 08; do
    h=lcs-akj-$n.syr.edu
    [[ "${h%%.*}" == "$(hostname -s)" ]] && h=$(hostname)
    hosts+=("$h")
done
export HOSTS="${hosts[*]}"

for p in ${WAIT_PIDS:-}; do
    echo "[$(ts)] waiting for pid $p"
    while kill -0 "$p" 2> /dev/null; do sleep 300; done
done
tags=()
for g in $G4S; do tags+=("g4_$(printf '%.2f' "$g" | tr . p)"); done
for t in "${tags[@]}"; do
    [[ -f $OUT/$t/device.json ]] || { echo "missing $OUT/$t/device.json" >&2; exit 1; }
done
dest() { echo "$OUT${SUB:+/$SUB}/$1"; }
echo "[$(ts)] ${#tags[@]} g4 values, w_p $WP ($NPTS points each) -> $OUT${SUB:+/$SUB}, $WORKERS workers/job"

scripts/grid.sh check || exit 1
scripts/grid.sh sync || exit 1
for t in "${tags[@]}"; do mkdir -p "$(dest "$t")"; done
for h in "${hosts[@]}"; do
    [[ "$h" == "$(hostname)" ]] && continue
    rsync -aR "$OUT" "$h:$PWD/" || exit 1
done

for t in "${tags[@]}"; do
    NAME=${TAG}_$t scripts/grid.sh launch OUT="$(dest "$t")" LEAK_DEVICE=$OUT/$t/device.json \
        WP=$WP ETAS=2 LEVELS=16 WORKERS=$WORKERS scripts/run_leak_sweep.sh || exit 1
done
for t in "${tags[@]}"; do
    NAME=${TAG}_$t COLLECT="$(dest "$t")" POLL=600 scripts/grid.sh wait \
        || echo "[$(ts)] ${TAG}_$t: some shard failed (continuing)"
    echo "[$(ts)] $t: $(cat "$(dest "$t")"/s*of4.jsonl 2>/dev/null | wc -l)/$NPTS points"
done

.venv/bin/python scripts/plot_kf_g4_scan.py "$OUT" > "$OUT/plot.log" 2>&1 \
    && echo "[$(ts)] plots -> $OUT/figs" || echo "[$(ts)] plot failed (see $OUT/plot.log)"
echo "[$(ts)] done"
