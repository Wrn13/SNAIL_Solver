#!/usr/bin/env bash
# Read-only snapshot of the lcs-akj boxes and the recent drivers (2026-12-15). Touches no results.
#   scripts/cluster_status.sh [HOURS]     # drivers whose log changed in the last HOURS (default 48)
set -uo pipefail
cd "$(dirname "$0")/.."
HOURS=${1:-48}
for h in lcs-akj-05.syr.edu lcs-akj-06.syr.edu lcs-akj-07.syr.edu lcs-akj-08.syr.edu; do
    if [[ "${h%%.*}" == "$(hostname -s)" ]]; then run() { bash -c "$1"; }
    else run() { ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" "$1"; }; fi
    echo "== ${h%%.*}"
    run "tmux ls -F '#{session_name} (since #{t:session_created})' 2> /dev/null | sed 's/^/  tmux  /' | head -20
         n=\$(tmux ls 2> /dev/null | wc -l); (( n > 20 )) && echo \"  ... \$n sessions\"
         nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2> /dev/null \
             | sed 's/^/  gpu   /'
         ps -u \$(id -u) -o comm=,args= | awk '\$1 ~ /^python/ && /scripts\\/|snail_solver/' | wc -l \
             | sed 's/^/  solver processes: /'" 2>&1 || echo "  (unreachable)"
done
echo "== drivers with log activity in the last ${HOURS} h (results/logs)"
find results/logs -maxdepth 1 -name '*.log' -mmin -$((HOURS * 60)) -printf '%T@ %p\n' 2> /dev/null | sort -rn \
    | while read -r _ f; do printf '  %-55s %s\n' "${f#results/logs/}" "$(tail -n1 "$f" | cut -c1-90)"; done
