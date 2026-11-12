#!/usr/bin/env bash
# ONE box's share of the drag_curve_1MHz_2026-10-23 calibration (delta = -250..+250 MHz,
# 1 MHz, eta = 1.3, pass A bare + chirp, pass C chirp + DRAG) with the coupler at its
# Kerr-free point (devices/6Gate4.7SNAIL_kerrfree.json: g4 = 3.54 MHz). Launched by
# scripts/chain_exact_then_calib.sh through grid.sh, which sets SHARD/NSHARDS.
#
# Writes the provenance record for this shard, then runs scripts/run_1mhz_wide.sh
# unchanged with DEVICE / LEVELS / OUT overridden.
set -uo pipefail
cd "$(dirname "$0")/.."
SHARD=${SHARD:?set SHARD}
NSHARDS=${NSHARDS:?set NSHARDS}
export OUT=${OUT:?set OUT}
export DEVICE=${DEVICE:-devices/6Gate4.7SNAIL_kerrfree.json}
export LEVELS=${LEVELS:-12}
scripts/provenance.sh "$OUT" "s${SHARD}of${NSHARDS}_$(hostname -s)" -- \
    "OUT=$OUT DEVICE=$DEVICE LEVELS=$LEVELS SHARD=$SHARD NSHARDS=$NSHARDS scripts/run_1mhz_wide.sh" \
    || { echo "provenance failed -- not running" >&2; exit 1; }
exec scripts/run_1mhz_wide.sh
