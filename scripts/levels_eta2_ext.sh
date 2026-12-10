#!/usr/bin/env bash
# Extend results/levels/levels_convergence_eta2_2026-11-06 with 17, 19, 22, 26 coupler levels
# (user request 2026-12-01). Same tool, points, device and pulse; OUT is seeded with a copy of the
# 11-06 kerrfree.jsonl (171 rows: 8..28 levels), so levels_convergence.py skips those and only runs
# the new levels; the plot then shows all 13 levels against the 28-level reference.
#   nohup setsid scripts/levels_eta2_ext.sh > results/logs/levels_eta2_ext.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
SRC=results/levels/levels_convergence_eta2_2026-11-06
OUT=${OUT:-results/levels/levels_convergence_eta2_ext_2026-12-01}
mkdir -p "$OUT/figs"
scripts/provenance.sh "$OUT" levels_eta2_ext -- "$0 $*" || exit 1
[[ -s $OUT/kerrfree.jsonl ]] || cp "$SRC/kerrfree.jsonl" "$OUT/kerrfree.jsonl"
.venv/bin/python -u scripts/levels_convergence.py "$OUT" --models kerrfree --eta 2.0 \
    --wps 0.423,0.466,0.490,0.894,0.983,1.012,1.227,1.277,1.286,1.516,1.570,1.618,1.701,1.840,1.858,1.948,2.196,2.232,2.295 \
    --levels 8,10,12,14,16,17,18,19,20,22,24,26,28 --workers ${WORKERS:-14} || exit 1
echo "rows: $(wc -l < $OUT/kerrfree.jsonl) (expect 247)"
.venv/bin/python scripts/plot_levels_eta2.py "$OUT" && echo "plot -> $OUT/figs"
echo "done"
