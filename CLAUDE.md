# SNAIL_Solver — working rules for Claude

Physics: charge-pumped SNAIL parametric coupler (Zhou thesis framework). Package `src/snail_solver`,
drivers in `scripts/`, devices in `devices/`, results in `results/` (gitignored entirely, READMEs included: they live only on disk).
Python via `uv`; install optional extras with `uv pip install`, NOT `uv sync` (sync drops the CUDA jax extras).

## Running pipelines come first
- **Never edit a module or driver that a running scan imports.** New studies go in NEW files that only
  import shared modules, and write to their own results dir — even when extending a function would be neater.
  Before touching a shared module, check that nothing on 05–08 is running it.
- While a pipeline runs, run targeted tests only (`pytest -k ...`), not the full suite.
- After code changes, re-sync the cluster (`SYNC_VENV=1` only if deps changed); remote boxes have no `.git` and no `uv`.

## Cluster (lcs-akj-05/06/07/08.syr.edu)
- 72-core aarch64, ~570 GB RAM, local disks, 06 is home. 08's GPU is 7 MIG slices and is shared with another user.
- lcs-akj-08 is usable, but the user may need it back at a moment's notice. `scripts/evacuate_box.sh`
  (`-n` = dry run) kills all our jobs on 08 and finishes the sharded GPU sweeps on 05/07/06. That works only for
  runs launched through `scripts/gpu_slots.sh` (`launch_stage`/`wait_stage`/`collect`). **New GPU drivers must use
  gpu_slots.sh, not their own launch/collect,** so that they can be moved. Other jobs on 08 are killed, not moved.
- GPU drivers use `scripts/gpu_slots.sh`; CPU grids use `scripts/grid.sh`.

## Data safety — these rules come from real data losses
- **Never copy result files (jsonl/h5/npz/logs) between boxes while any shard is still writing.** Collect only
  after the driver logs "done" (`grid.sh`/`gpu_slots.sh` collect does this). For an early look, copy to the
  scratchpad, never into `results/`.
- **Shard first, then skip done points** — never filter-then-shard (per-box state makes partitions disagree).
- **Collect from each box only the shard files that box writes** (`rsync -u`); never pull a whole remote shard tree.
- **A run that logged "done" is not proof it is complete.** Count result rows against the jobs file before
  reporting or plotting.
- Copy `device.json` into the run's OUT before pushing to remotes (remote paths may predate the reorganization).

## Provenance
- Every new run script calls `scripts/provenance.sh DIR NAME -- CMD` before solving and refuses to start if it fails.
- Every run gets `results/<topic>/<what>_<date>/README.md` (geometry, true command, caveats, status) and a row in
  `results/README.md`. Topic folders: calibrated, floquet, flux_op, g4_scan, leak_sweeps, levels, models,
  other_device, studies, three_qubit, validation, logs.

## Fix code, don't re-run grids
- When a large scan has bad/missing columns: fix the defect, salvage offline from stored data, and state plainly
  what is unrecoverable. **Do not propose re-running the grid, in whole or in part.**
- Salvage pattern: reclassify from stored records and write `*_flagged.json` beside the originals; never mutate them.
- Any new large stage (e.g. a 1 MHz "stage F" after a coarse map) needs an explicit user OK.

## Physics conventions
- Device and SNAIL-table frequencies (`freq_GHz`, `g_n_MHz`) are LINEAR (f, not ω); multiply by 2π exactly once.
- Chirp: ONE method only — gate-shaped probe → measured Rabi ridge (tracked, smoothed to its noise) → static δ0
  split → drive-dependent part / M2 ("rabi" weight). No fitted shift laws, method options, or compat shims.
  Keep the cache keys (`probe_shape "gate"`, `moment_weighting "rabi"`, `chirp_source "ridge"`).
- Floquet branches: follow branches by continuity (Hungarian) in |η|; max-overlap / max-weight tracking jumps
  branches above |η| ~ 1. Floquet weight is dressing, not leakage.
- Truncation: judge convergence away from the w_p ≈ w_s/n coupler-heating points (the user knows they are bad);
  report which points were excluded. `top_max` does not detect coupler-ladder truncation, so compare cutoffs directly.
- scqubits transmons: pump drive in the FLUX gauge; use ≥5 transmon levels (3 is O(1) wrong at |η| 2).

## Figures
- Heat maps use `scripts/flux_plot_style.py`: leakage `magma_r` LogNorm(1e-4, 1), transfer `viridis` 0..1,
  Kerr-free line blue dashed. `*.png` is gitignored; commit PDFs for paper figures.

## Working style
- Don't block the session waiting on runs: check progress, report partial results, and use background
  monitoring for long waits.
- Git: commit on the current branch when asked; push only when asked.
