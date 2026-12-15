---
name: new-scan
description: Plan, build and launch a new sharded GPU leakage sweep or map on the lcs-akj boxes (devices, jobs file, gpu_slots.sh driver, provenance, README, launch, monitoring). Use when the user asks for a new scan, map, sweep or stage, or to extend one to a new parameter range.
---

# New scan

Follow these steps in order. CLAUDE.md's rules apply throughout; the ones that bite most often are
repeated here.

## 1. Agree on the plan before writing code
State back to the user, in a few lines:
- question being answered and the comparison it feeds (which existing map/run is the baseline)
- device(s): base device path, what varies, the coupler model (Duffing / TQ / snail-poly / scqubits)
- grid: w_p range and step, |eta| values, g4/flux/qubit axis, levels; **total point count**
- stages: a levels check (L, e.g. 16 vs 24) first, then coarse (C); fine stages (F, 1 MHz) need an explicit OK
- boxes, and a wall-time estimate from a comparable finished run (its log's s/pt)

Ask only what changes the plan. A big fine stage is never started without the user's OK.

## 2. Code: new files only
- Driver `scripts/<name>.sh`, device generator `scripts/make_<name>_devices.py` if needed, plot
  `scripts/plot_<name>.py`. Do not edit shared modules or drivers a running scan imports;
  check with `scripts/cluster_status.sh` first.
- Copy the structure of `scripts/g4_order_scan.sh`: header comment with the user's request, date, physics,
  models and the exact launch line; `set -uo pipefail`; `OUT=${OUT:?}`; `source scripts/gpu_slots.sh`;
  `scripts/provenance.sh "$OUT" <name> -- "$0 $*" || exit 1`; jobs file
  `{"eta", "levels", "groups": [{"device", "out", "wp"}]}` with every group `out` under `$OUT`;
  per stage `push_out`, `launch_stage`, `wait_stage`, `check_stage`; plot; `echo "[$(ts)] done"`.
- **Use gpu_slots.sh's launch/wait/collect, never a private copy**: that is what makes the run movable by
  `scripts/evacuate_box.sh` and keeps collect safe (own shard files only, `rsync -u`).
- Copy every device.json into `$OUT/devices/` (remote boxes may lack the source paths).
- Frequencies in devices and the SNAIL table are linear GHz/MHz (f, not omega).

## 3. Check before launching
- Dry-run the device and jobs generation locally; print the point count and compare with the plan.
- Run the targeted tests for any new module (`.venv/bin/python -m pytest tests/<file> -q`).
- Run one or two points on one GPU, read the s/pt and confirm the rows look sane (leak, transfer, top_max).
- Commit the new files on main (the user prefers committing before launch so provenance points at a commit);
  push only if asked.

## 4. Launch
```
OUT=results/<topic>/<what>_<YYYY-MM-DD> nohup setsid scripts/<name>.sh > results/logs/<name>.log 2>&1 &
```
- `<topic>` is one of the folders in `results/README.md`.
- Write `$OUT/README.md` straight away: question, geometry, true command, stages, status **running**, caveats.
  Add a row to `results/README.md` with status running.
- Save or update a project memory with the OUT, log, driver, ETA and what to check when it finishes.

## 5. Watch without blocking
Use a background Monitor on the driver log (e.g. until `grep -q "done" results/logs/<name>.log`) and keep
working. For a peek at live rows, rsync into the scratchpad, never into results/ (a hook enforces this).
When it finishes, use the `finish-run` skill.
