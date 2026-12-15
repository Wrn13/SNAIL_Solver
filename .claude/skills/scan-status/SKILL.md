---
name: scan-status
description: Report what is running on the lcs-akj cluster and how far each run has got (sessions, GPUs, driver logs, rows vs jobs, ETA) without touching results. Use when the user asks for status, progress, "is X done", what's running, or whether a box is free.
---

# Scan status (read-only)

1. Run `scripts/cluster_status.sh [HOURS]`: tmux sessions, GPU use and solver-process count per box,
   plus the last line of every driver log that changed recently.
2. For each run the user cares about (or each active driver log), find its OUT from the driver log
   or the launch line in the driver's header, then:
   - stage and progress: `tail -n 5 results/logs/<name>.log`; per-shard progress from the shard logs.
     The runner prints `[done/total] ... s/pt eta X h`. On a remote box, read it with
     `ssh <box> tail -n1 <repo>/<OUT>/logs/*.log`.
   - rows already home: `.venv/bin/python scripts/check_jobs_complete.py <OUT>/jobs_<ST>.json`.
     Remote rows aren't home until the driver's collect, so add the remote shard counts read over ssh
     (`ssh <box> 'cat <repo>/<OUT>/.../s*gpu.jsonl | wc -l'`) for the live total.
3. **Never copy live result files into results/.** To look at live data, rsync into the scratchpad.
4. Report one short table per run: stage, points done / total, rate, ETA (clock time), boxes, anomalies
   (a shard with no progress for > 30 min, errors in shard logs, a dead tmux session while the driver
   waits, a GPU at 0 % with a session alive).
5. "done" in a log is not proof the run is complete: a finished run is reported complete only after
   `check_jobs_complete.py` shows 0 missing.
6. If something looks stuck, diagnose and propose a fix. Don't kill or relaunch anything without the
   user's OK, except `scripts/evacuate_box.sh` when the user asks to free a box.
