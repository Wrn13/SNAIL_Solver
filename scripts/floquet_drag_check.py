"""Does Floquet-beat DRAG remove the leaks it targets? A check on the precomputed list.

For every pump in the resonance list (build_resonance_table.py) with at least one
eligible channel, the leakage sweep's uncalibrated pulse (leak_sweep.point: same
device, levels, t_g, dressed basis) is replayed with three DRAG variants:

    floquet   the eligible channels, beat following the tracked Delta(|eta(t)|)
    static    the same channels at their zero-drive beat only (Stark poly dropped) --
              what a static, audit-style beat gives
    flipped   floquet with every beat negated: the sign check (a correct sign must
              beat its flip; see the 2026-10-21 beat-sign bug)

and compared with the sweep's own DRAG-off leakage at that point. Also records the
DRAG correction ratio (device_utils.drag_correction_ratio).

Usage:  floquet_drag_check.py OUT [TABLE] [SWEEP_DIR] [--workers N]
Results: OUT/check.jsonl, one line per (pump, variant).
"""
import argparse
import dataclasses
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import leak_sweep as L  # noqa: E402
from snail_solver import floquet_drag as FD  # noqa: E402

VARIANTS = ("floquet", "static", "flipped")


def variant(chs, kind):
    if kind == "floquet":
        return list(chs)
    if kind == "static":
        return [dataclasses.replace(c, stark_poly_GHz=()) for c in chs]
    return [dataclasses.replace(c, beat_GHz=-c.beat_GHz,
                                stark_poly_GHz=tuple(-v for v in c.stark_poly_GHz)) for c in chs]


def run(job):
    from snail_solver.device_utils import build_coupler, drag_correction_ratio
    from snail_solver.subharmonic_convergence import config_at_wp
    wp, eta, levels, kind, chs = job
    r = L.point((wp, eta, levels), channels=chs)
    dev, branch = L.device()
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels)
    cpl, _w, _pk = build_coupler(cfg, r["t_g_ns"], 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    ratio = drag_correction_ratio(FD.attach(cpl, chs))
    r.pop("U_re"), r.pop("U_im")
    return dict(r, variant=kind, drag_ratio=ratio, channels=[c.label for c in chs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("table", nargs="?", default="results/floquet/floquet_peaks_2026-10-29/resonances.json")
    ap.add_argument("sweep", nargs="?", default="results/leak_sweeps/leak_sweep_24lvl_2026-10-29")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    table = FD.load_table(a.table)
    base = {(round(r["w_p_GHz"], 6), r["eta"]): r
            for p in glob.glob(os.path.join(a.sweep, "s*.jsonl")) for r in map(json.loads, open(p))}
    pumps = sorted({(r["w_p_GHz"], r["eta_peak"], r["levels"]) for r in table["records"]
                    if r["eligible"]})
    jobs = []
    for wp, eta, levels in pumps:
        chs, _skipped = FD.channels_at(table, wp, eta_peak=eta)
        for kind in VARIANTS:
            jobs.append((wp, eta, levels, kind, variant(chs, kind)))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "check.jsonl")
    print(f"{len(pumps)} pumps x {len(VARIANTS)} variants = {len(jobs)} pulses", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(path, "w") as f:
        futs = {ex.submit(run, j): j for j in jobs}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                r = fu.result()
            except Exception as e:                       # keep going; log and skip
                print(f"w_p={j[0]:.3f} {j[3]} FAILED: {e!r}", flush=True)
                continue
            b = base.get((round(j[0], 6), j[1]))
            r["leak_off"] = None if b is None else b["leak"]
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"w_p={r['w_p_GHz']:.3f} {r['variant']:8s} leak={r['leak']:.3e} "
                  f"(off {r['leak_off']:.3e}) ratio={r['drag_ratio']:.3f} {r['seconds']:.0f}s",
                  flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
