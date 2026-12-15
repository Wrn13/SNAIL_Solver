---
name: finish-run
description: Wrap up a finished scan: verify completeness and convergence, plot, write up findings in the run README and results index, update memory, commit. Use when a run's driver logs "done", or the user asks to analyse, close out or write up a finished run.
---

# Finish a run

1. **Writers gone.** Check with `scripts/cluster_status.sh`: no session or solver process of this run on
   any box. The driver's own collect has normally pulled the rows; if it hasn't, collect with the gpu_slots
   functions (`OUT=... source scripts/gpu_slots.sh; collect`), never by a hand-written rsync of the whole tree.
2. **Complete.** `.venv/bin/python scripts/check_jobs_complete.py <OUT>/jobs_<ST>.json` for every stage:
   0 missing. Also check for duplicate points (rows > points). If anything is missing, find out why
   (shard log errors, a moved slot, filter-then-shard) before plotting. Don't propose re-running the grid:
   fix the cause and fill only the gaps, with the user's OK.
3. **Converged.** Read the levels check (`levels_check.txt` or the L-stage comparison) and `top_max`.
   Judge convergence away from the w_p ~ w_s/n coupler-heating points, and say which points were excluded.
4. **Plot** with the run's plot script; heat maps use `scripts/flux_plot_style.py` (leakage magma_r
   LogNorm 1e-4..1, transfer viridis 0..1, blue dashed Kerr-free line). Look at the figures yourself
   (Read the PNG) before describing them: check for stripes, missing columns and broken colour scales.
5. **Findings.** Compare with the baseline named when the run was planned. Give numbers (usable points with
   leak < 1e-3 and T > 0.9, best point, band edges) and say what is and isn't established.
6. **Write it down.**
   - `<OUT>/README.md`: status **current** (or **reference**), completion counts, levels verdict,
     findings, figure list, caveats.
   - `results/README.md`: update the run's row (status, one-line result).
   - Project memory: mark the run DONE with the date and the 1-3 findings that matter later. Drop the
     operational detail (pids, tmux names).
7. **Commit** the plot script and any docs/ or paper PDFs (PNGs and all of results/ are gitignored, so the
   run README is not versioned: make it complete).
   Push only if asked.
8. Tell the user the result in a few lines, with the figure paths, and the natural next step
   (e.g. a fine stage), which needs their OK.
