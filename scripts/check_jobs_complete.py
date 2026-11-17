"""Exit 1 (and list the gaps) unless every (out, w_p) of a leak_sweep_gpu jobs file has a row.

    check_jobs_complete.py JOBS.json
"""
import glob
import json
import os
import sys

J = json.load(open(sys.argv[1]))
want = miss = 0
gaps = {}
for g in J["groups"]:
    got = set()
    for f in glob.glob(os.path.join(g["out"], "s*of*.jsonl")):
        for line in open(f):
            try:
                got.add(round(json.loads(line)["w_p_GHz"], 6))
            except (ValueError, KeyError):
                pass
    m = [w for w in g["wp"] if round(float(w), 6) not in got]
    want += len(g["wp"])
    miss += len(m)
    if m:
        gaps[g["out"]] = len(m)
print(f"{sys.argv[1]}: {want - miss}/{want} points present, {miss} missing")
for k, v in sorted(gaps.items()):
    print(f"  {k}: {v} missing")
sys.exit(1 if miss else 0)
