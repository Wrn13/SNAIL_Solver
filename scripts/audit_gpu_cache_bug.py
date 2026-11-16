"""Find the rows the leak_sweep_gpu.py cache bug (fixed 2026-11-12) made wrong.

Before the fix run_batch cached the compiled runner under a key of shapes only
(t_g, n_seg, steps_per_seg, order, sq, batch size); the runner bakes in the engine it was
built for, so a later batch in the same worker with the same key but a DIFFERENT coupler
(another g4) silently used the first coupler's Hamiltonian. This replays each worker's batch
sequence exactly as leak_sweep_gpu.main/run_batch formed it (same job order, shard
selection, even chunking + padding, same step plan) and lists every batch whose shape key was
first compiled for a different engine. Writes OUT_JSON: {run: {"contaminated": [[out_dir,
w_p], ...], "n_batches": ..., "n_bad_batches": ...}}.

    audit_gpu_cache_bug.py RUN.json OUT_JSON [--workers 10]

RUN.json: {"name": {"jobs": path, "nsh": 28, "slots": [[shard indices], ...], "batch": 64,
"cr": 0.3, "done_before": {out_dir: [w_p...]} (optional)}}
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def worker_batches(spec, idx):
    J = json.load(open(spec["jobs"]))
    n = spec["nsh"]
    done = {k: set(round(float(w), 6) for w in v) for k, v in (spec.get("done_before") or {}).items()}
    jobs = []
    for g in J["groups"]:
        d = done.get(g["out"], set())
        jobs += [(g["device"], g["out"], float(w)) for w in g["wp"] if round(float(w), 6) not in d]
    jobs = [j for k, j in enumerate(jobs) if k % n in idx]
    by = {}
    for dev, out, w in jobs:
        by.setdefault((dev, out), []).append(w)
    batches = []
    for (dev, out), wps in by.items():
        nb = -(-len(wps) // spec["batch"])
        bs = -(-len(wps) // nb)
        for b0 in range(0, len(wps), bs):
            chunk = wps[b0:b0 + bs]
            batches.append((dev, out, chunk + [chunk[-1]] * (bs - len(chunk))))
    return J["eta"], J["levels"], batches


def audit_worker(args):
    name, spec, idx = args
    import leak_sweep_gpu as G
    from snail_solver import jax_engine as J
    eta, levels, batches = worker_batches(spec, idx)
    first = {}                 # the single cached runner: its key and engine fingerprint
    bad, eng_cache = [], {}
    for dev, out, chunk in batches:
        preps = [G.prepare(dev, w, eta, levels) for w in chunk]
        c0 = preps[0]["cpl"]
        if dev not in eng_cache:
            eng = J.build_engine(c0)
            fp = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in
                                       (eng.M, eng.term, eng.row, eng.col, eng.val, eng.H_anh,
                                        eng.n_pos, eng.n_neg))).hexdigest()
            eng_cache[dev] = (eng, fp)
        eng, fp = eng_cache[dev]
        t_g = preps[0]["t_g"]
        omegas = [p["cpl"].frequency_vector() for p in preps]
        max_Omega = max(float(np.abs(eng.M @ om).max()) for om in omegas)
        n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1
        n_seg = n_out - 1
        n_steps = int(np.ceil(t_g * max_Omega / spec["cr"]))
        sps = int(np.ceil(n_steps / n_seg))
        # step_plan reads the engine's reference pulse (its own cpl = first one built)
        eng_b = J.build_engine(c0)
        _, order, sq = eng_b.step_plan(t_g, eng_b.omega_vec0, None, spec["cr"], n_seg * sps)
        key = (t_g, n_seg, sps, order, sq, len(preps))
        # run_batch kept ONE cached runner: rebuilt when the key changed, reused (with the
        # engine it was built for) while consecutive batches kept the same key
        if first.get("key") != key:
            first = {"key": key, "fp": fp}
        elif first["fp"] != fp:
            bad += [[out, round(w, 6)] for w in sorted(set(chunk))]
    return name, len(batches), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    runs = json.load(open(a.runs))
    tasks = [(name, spec, slot) for name, spec in runs.items() for slot in spec["slots"]]
    res = {name: {"contaminated": [], "n_batches": 0, "n_bad_points": 0} for name in runs}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, nb, bad in ex.map(audit_worker, tasks):
            res[name]["n_batches"] += nb
            res[name]["contaminated"] += bad
    for name in res:
        res[name]["n_bad_points"] = len(res[name]["contaminated"])
        print(f"{name}: {res[name]['n_batches']} batches, {res[name]['n_bad_points']} contaminated points")
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
