#!/usr/bin/env bash
# Refresh results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06/figs/live_infidelity.png every
# INTERVAL s (default 1200) while chain_kf_eta2_calib.sh or kf_eta2_lo_passC.sh runs: pulls the finished
# column JSONs (only) from every box into R/figs/.live/<box>/ (never into the run's own
# dirs, so grid.sh collect is untouched), then replots. One last plot after the chain exits.
# Detached, survives the session:
#   nohup setsid scripts/plot_kf_eta2_live.sh > results/logs/plot_kf_eta2_live.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
R=results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06
L=$R/figs/.live
INTERVAL=${INTERVAL:-1200}
pull() {
    for n in 05 07 08; do
        h=lcs-akj-$n.syr.edu
        [[ "lcs-akj-$n" == "$(hostname -s)" ]] && continue
        mkdir -p "$L/$n"
        rsync -az --timeout=60 -e "ssh -o ConnectTimeout=10 -o BatchMode=yes" \
            --include='*/' --include='col_*.json' --exclude='*' --prune-empty-dirs \
            "$h:$PWD/$R/" "$L/$n/" 2>/dev/null || echo "pull from $h failed"
    done
}
while pgrep -f "chain_kf_eta2_calib.sh|kf_eta2_lo_passC.sh" >/dev/null; do
    pull
    .venv/bin/python scripts/plot_kf_eta2_live.py "$R" --live "$L" || echo "plot failed"
    sleep "$INTERVAL"
done
pull
.venv/bin/python scripts/plot_kf_eta2_live.py "$R" --live "$L"
echo "chain finished; final plot written"
