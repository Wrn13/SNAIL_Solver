"""Coupler-level convergence of the uncalibrated leakage (leak_sweep.point, unchanged).

13 test points at |eta| = 1.3 -- per band the 10/50/90 % leakage quantiles of the
Kerr-free 24-level sweep, plus the 3 w_p ~ w_s resonance at 1.570 GHz (n_c ~ 6) --
re-run at fewer coupler levels for three couplers:

    g4=0       results/floquet/floquet_wide_2026-10-28/device.json   (reference: leak_sweep_eta1p3_24lvl_2026-11-02)
    kerrfree   results/models/kerrfree_2026-11-04/device.json        (reference: kerrfree_2026-11-04)
    exact015   results/models/exact_snail_2026-11-04/alpha015/device.json (reference: exact_snail_2026-11-04/alpha015)

The 24-level reference is taken from those sweeps (same code, same point). Writes
OUT/<model>.jsonl, one leak_sweep record per line plus "model"; a re-run skips done
(model, w_p, levels).

Usage:  levels_convergence.py OUT [--levels 6,8,10,12,14,16,20] [--models g4=0,kerrfree,exact015]
                              [--workers 12] [--eta 1.3] [--wps W1,W2,...]

--eta / --wps (added 2026-11-06) run the same test at another drive and other points;
there is then no 24-level sweep to borrow, so include the reference levels in --levels
(e.g. ...,24,28) and the plot uses the largest level present as the reference.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    "g4=0": "results/floquet/floquet_wide_2026-10-28/device.json",
    "kerrfree": "results/models/kerrfree_2026-11-04/device.json",
    "exact015": "results/models/exact_snail_2026-11-04/alpha015/device.json",
}
REFS = {
    "g4=0": "results/leak_sweeps/leak_sweep_eta1p3_24lvl_2026-11-02/s*of4.jsonl",
    "kerrfree": "results/models/kerrfree_2026-11-04/s*of4.jsonl",
    "exact015": "results/models/exact_snail_2026-11-04/alpha015/s*of4.jsonl",
}
ETA = 1.3
WPS = [0.410, 0.462, 0.496,  1.206, 1.232, 1.328,  1.520, 1.570, 1.644, 1.722,
       1.890, 1.924, 1.938]


def run(model, wp, levels, eta=ETA):
    import leak_sweep as L
    L.DEVICE = MODELS[model]
    r = L.point((wp, eta, levels))
    r["model"] = model
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--levels", default="6,8,10,12,14,16,20")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eta", type=float, default=ETA)
    ap.add_argument("--wps", default=None)
    a = ap.parse_args()
    wps = [float(x) for x in a.wps.split(",")] if a.wps else WPS
    os.makedirs(a.out, exist_ok=True)
    levels = [int(x) for x in a.levels.split(",")]
    models = a.models.split(",")
    done = set()
    for m in models:
        p = os.path.join(a.out, f"{m}.jsonl")
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                done.add((m, round(r["w_p_GHz"], 6), r["levels"]))
    jobs = [(m, w, n) for m in models for w in wps for n in levels
            if (m, round(w, 6), n) not in done]
    # most expensive first (exact, many levels) so nothing straggles
    jobs.sort(key=lambda j: -(j[2] ** 2) * (7 if j[0].startswith("exact") else 1))
    print(f"{len(jobs)} runs on {a.workers} workers", flush=True)
    files = {m: open(os.path.join(a.out, f"{m}.jsonl"), "a") for m in models}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, *j, a.eta): j for j in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            m, w, n = futs[fu]
            try:
                r = fu.result()
            except Exception as e:
                print(f"[{k}/{len(jobs)}] {m} w_p={w} L={n} FAILED: {e!r}", flush=True)
                continue
            files[m].write(json.dumps(r) + "\n")
            files[m].flush()
            print(f"[{k}/{len(jobs)}] {m} w_p={w:.3f} L={n} leak={r['leak']:.2e} "
                  f"top={r['top_max']:.1e} n_c={r['n_c_max']:.2f} {r['seconds']:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()
