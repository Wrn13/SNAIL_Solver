"""Spectator sweep: a fixed gate pair (a, b) at a fixed w_p, the third qubit (spectator) swept.

leak_sweep_3q_gpu.py batches over w_p with the spectator fixed; here it is the other way round:
every group has ONE w_p and a LIST of spectator frequencies. prepare / evolve / rows_from are
leak_sweep_3q_gpu's (same pulse, same TQ wrapping, same dressed |a b 0_c 0_spec> block, same rows).

Study (user request 2026-12-01): the 1-2 gate (q1 = 3.5, q2 = 3.8, w_p = 0.3, branch above) with q3
as the spectator 3.5 .. 5.5 GHz, on a g4 grid (scripts/q12_g4_sweep.sh).

JOBS.json: {"eta", "levels", "groups": [{"device", "out", "wp": 0.3, "spec": [...], "gate": "12"}]}
Rows: those of leak_sweep_3q_gpu (w3_GHz there is qubit b; here the swept qubit is spec_GHz).
Done points are keyed by spec_GHz; the FULL point list is sharded first, then done points skipped.

    leak_sweep_3q_spec_gpu.py --jobs JOBS.json --shard i[,j,...]/n [--batch 32] [--cr 0.3]
    leak_sweep_3q_spec_gpu.py --check JOBS.json     (exit 1 unless every (out, spec) has a row)
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leak_sweep_3q_gpu as Q      # noqa: E402  (prepare, evolve, rows_from)


def done_specs(out):
    s = set()
    for f in glob.glob(os.path.join(out, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                s.add(round(r["spec_GHz"], 6))
    return s


def check(path):
    J = json.load(open(path))
    want = miss = 0
    gaps = {}
    for g in J["groups"]:
        got = done_specs(g["out"])
        m = [s for s in g["spec"] if round(float(s), 6) not in got]
        want += len(g["spec"])
        miss += len(m)
        if m:
            gaps[g["out"]] = len(m)
    print(f"{path}: {want - miss}/{want} points present, {miss} missing")
    for k, v in sorted(gaps.items()):
        print(f"  {k}: {v} missing")
    return 1 if miss else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cr", type=float, default=0.3)
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        sys.exit(check(a.check))
    import jax
    jax.config.update("jax_enable_x64", True)
    spec = json.load(open(a.jobs))
    eta, levels = float(spec["eta"]), int(spec["levels"])
    idx, n = a.shard.split("/")
    n = int(n)
    idx = [int(x) for x in idx.split(",")]
    i = idx[0]
    jobs = []                         # shard the FULL list first, then skip done points
    for g in spec["groups"]:
        jobs += [(g["device"], g["out"], float(g["wp"]), float(s), g["gate"]) for s in g["spec"]]
    jobs = [j for k, j in enumerate(jobs) if k % n in idx]
    done = {out: done_specs(out) for out in {j[1] for j in jobs}}
    jobs = [j for j in jobs if round(j[3], 6) not in done[j[1]]]
    print(f"shards {idx}/{n} on {jax.devices()}: {len(jobs)} points to run", flush=True)
    t_start, ndone = time.time(), 0
    by = {}
    for dev, out, w, sp, gate in jobs:
        by.setdefault((dev, out, w, gate), []).append(sp)
    for (dev, out, w, gate), sps in by.items():
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"s{i}of{n}gpu.jsonl")
        nb = -(-len(sps) // a.batch)
        bs = -(-len(sps) // nb)
        for b0 in range(0, len(sps), bs):
            chunk = sps[b0:b0 + bs]
            chunk = chunk + [chunk[-1]] * (bs - len(chunk))
            preps = [Q.prepare(dev, w, eta, levels, sp) for sp in chunk]
            t0 = time.time()
            Psi, tm, nm, steps = Q.evolve(preps, a.cr)
            rows = Q.rows_from(preps, Psi, tm, nm, steps, eta, levels, gate,
                               (time.time() - t0) / len(preps))
            seen = set()
            with open(path, "a") as fh:
                for r in rows:
                    if r["spec_GHz"] in seen:
                        continue
                    seen.add(r["spec_GHz"])
                    fh.write(json.dumps(r) + "\n")
            ndone += len(seen)
            el = time.time() - t_start
            print(f"[{ndone}/{len(jobs)}] {os.path.basename(out)} spec {chunk[0]:.3f}..{chunk[-1]:.3f} "
                  f"{el / ndone:.2f} s/pt  eta {el / ndone * (len(jobs) - ndone) / 3600:.1f} h",
                  flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
