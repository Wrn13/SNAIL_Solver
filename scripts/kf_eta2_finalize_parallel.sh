#!/usr/bin/env bash
# Speed-up for the Kerr-free |eta| = 2.0 chain's finalize (2026-11-10). finalize_5mhz_fine.sh
# runs Phase B (scripts/curve_drag_vs_bare.py: chirp+DRAG and bare-with-refit traces) part by
# part on ONE box with 12 workers (~20 h for all parts). curve_drag_vs_bare.py reuses every
# trace already in its OUT json, so this pre-scores the parts the chain has not reached yet,
# in parallel on the idle boxes, and copies each OUT json home; when the chain gets there it
# reuses them all. Same script, same inputs, unchanged; only WHERE and how many workers.
#
#   05: peaks_hi passA -> peaks_hi/curves_nodrag_fine.json        (64 workers)
#   07: peaks_hi passC -> peaks_hi/curves_subharmleak_fine.json   (64)
#   08: hi passC       -> hi/curves_subharmleak_fine.json         (32)
#       lo passA       -> lo/curves_nodrag_fine.json              (32)
#   06 (home): peaks_lo passA -> peaks_lo/curves_nodrag_fine.json (40; the chain's own hi
#       passA Phase B keeps its 12)
# lo / peaks_lo passC have no .h5 (pass C skipped there): nothing to score.
#   nohup setsid scripts/kf_eta2_finalize_parallel.sh > results/logs/kf_eta2_finalize_parallel.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
ts() { date '+%F %T'; }
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
ENV="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1"

job() {                                   # job HOST PART PASS OUTNAME WORKERS
    local h=$1 part=$2 pass=$3 name=$4 w=$5 dir=$R/$2/$3 out=$R/$2/$4
    local h5 log=$R/$part/$pass/phaseB_parallel.log
    h5=$(ls "$dir"/*.h5 | tr '\n' ',' | sed 's/,$//')
    echo "[$(ts)] $h: $dir -> $out ($w workers)"
    if [[ "$h" == local ]]; then
        env $ENV .venv/bin/python scripts/curve_drag_vs_bare.py "$h5" "$out" "$w" > "$log" 2>&1
    else
        ssh "$h" "mkdir -p $PWD/$dir" &&
        rsync -a "$dir"/*.h5 "$h:$PWD/$dir/" &&
        ssh "$h" "cd $PWD && env $ENV .venv/bin/python scripts/curve_drag_vs_bare.py '$h5' '$out' $w" \
            > "$log" 2>&1 &&
        rsync -a "$h:$PWD/$out" "$out"
    fi
    local rc=$?
    echo "[$(ts)] $h: $out exit $rc ($(tail -1 "$log"))"
}

job lcs-akj-05.syr.edu peaks_hi passA_fine curves_nodrag_fine.json      64 &
job lcs-akj-07.syr.edu peaks_hi passC_fine curves_subharmleak_fine.json 64 &
job lcs-akj-08.syr.edu hi       passC_fine curves_subharmleak_fine.json 32 &
job lcs-akj-08.syr.edu lo       passA_fine curves_nodrag_fine.json      32 &
job local              peaks_lo passA_fine curves_nodrag_fine.json      40 &
wait
echo "[$(ts)] all parallel Phase B jobs done"
