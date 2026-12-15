#!/usr/bin/env python3
"""PreToolUse(Bash) guard: refuse rsync/scp of results/ between the lcs-akj boxes while a solver
process is still running on a box the copy touches (2026-12-15).

Why: copying live shard files lost data twice (2026-11-11: a pull replaced 06's live s1of4.jsonl
with a stale 2-row copy; 2026-11-16: stale remote copies overwrote 14,740 fresh rows). Drivers
collect on their own once writers exit (grid.sh / gpu_slots.sh); this only checks commands Claude
types. A copy INTO /tmp (the scratchpad) is allowed: that is the safe way to peek at a live run.

Fails closed: if a box cannot be checked, the copy is refused.
"""
import json
import re
import shlex
import socket
import subprocess
import sys

# solver processes: the executable itself is python, running a repo script or snail_solver module
# (matching on comm, not the whole command line, so shells that merely quote such text don't count)
WRITER = ("ps -u $(id -u) -o pid=,comm=,args= | awk '$2 ~ /^python/ && /scripts\\/|snail_solver/"
          " && !/guard_live_shards/' | cut -c1-140 | head -3")
HOST = re.compile(r"\b(lcs-akj-0[5-8])(?:\.syr\.edu)?:")


def busy(host):
    """host's running solver processes ('' if none); raises if the box cannot be checked."""
    cmd = WRITER
    if host.split(".")[0] == socket.gethostname().split(".")[0]:
        out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=10)
    else:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host + ".syr.edu", cmd],
                             capture_output=True, text=True, timeout=15)
        if out.returncode not in (0, 1):
            raise RuntimeError(out.stderr.strip() or f"ssh exit {out.returncode}")
    return out.stdout.strip()


def deny(reason):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))
    sys.exit(0)


cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
for part in re.split(r"&&|\|\||;|\n|\|", cmd):
    try:
        toks = shlex.split(part)
    except ValueError:
        toks = part.split()
    if not toks or not any(t in ("rsync", "scp") or t.endswith(("/rsync", "/scp")) for t in toks[:3]):
        continue
    if "results" not in part or not HOST.search(part):
        continue
    args = [t for t in toks if not t.startswith("-")]
    dest = args[-1] if args else ""
    if dest.startswith("/tmp/") and not HOST.search(dest):
        continue                                  # pulling into the scratchpad: a safe peek
    boxes = {m.group(1) for m in HOST.finditer(part)}
    if not HOST.search(dest):
        boxes.add(socket.gethostname().split(".")[0])   # destination is this box's results/
    for b in sorted(boxes):
        try:
            procs = busy(b)
        except Exception as e:                    # noqa: BLE001
            deny(f"guard_live_shards: could not check {b} for running writers ({e}); not copying "
                 "results/ blind. Copy into the scratchpad instead, or check the box first.")
        if procs:
            deny(f"guard_live_shards: {b} still runs solver processes, so its result files may be "
                 f"live:\n{procs}\nNever copy result files between boxes while a shard writes "
                 "(CLAUDE.md, Data safety). For an early look, rsync into the scratchpad (/tmp/...); "
                 "otherwise wait for the driver's collect.")
sys.exit(0)
