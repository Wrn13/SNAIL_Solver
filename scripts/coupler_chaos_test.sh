#!/usr/bin/env bash
# Chaos test of the low-g4 overheated region of the g4 x w_p maps (scripts/coupler_chaos_test.py).
# CPU only (JAX_PLATFORMS=cpu): the GPU is left to running scans. Reads the finished g4 scans.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/studies/coupler_chaos_2026-11-24}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"
scripts/provenance.sh "$OUT" coupler_chaos -- "$0 $*"
export JAX_PLATFORMS=cpu
$PY scripts/coupler_chaos_test.py check
$PY scripts/coupler_chaos_test.py classical --out "$OUT" --wp-step 0.02 --g4-step 0.05 --traj 32 --T 300
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  $PY scripts/coupler_chaos_test.py floquet --out "$OUT" --g4-step 0.25 --levels 60,90 --procs 48
$PY scripts/coupler_chaos_test.py compare --out "$OUT"
echo "done"
