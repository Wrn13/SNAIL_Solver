"""Replay calibrated gates at a different coupler cutoff -- nothing re-calibrated.

Each calibrated column of a pass-A scan (subharmonic_gate_scan .h5, 9 levels) is
scored again with ``tune_up_sweep.score_gate`` at LEVELS coupler levels, playing
exactly the pulses curve_drag_vs_bare.py scored:

    chirp   the calibrated operating point and its ridge chirp (t_g from step 4)
    bare    no chirp, at the length/amp_scale curve_drag_vs_bare.py refitted for it
            (read from CURVES, so the bare pulse is the same one, not a new refit)

so any difference from CURVES is the cutoff alone: the 9-level calibration cannot see
a coupler ladder it truncates (results/leak_sweeps/leak_sweep_eta1p3_24lvl_2026-11-02 vs the
9-level scan near 1.85 GHz). Columns are taken every STRIDE MHz in [LO, HI] GHz.

Usage:  replay_levels.py OUT.jsonl SCAN.h5[,...] CURVES.json [--levels 24]
            [--lo 1.5 --hi 2.0 --stride 5] [--shard i/N] [--workers W]
One JSON line per (column, variant), written as each finishes.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed



# as in curve_drag_vs_bare.py (which parses sys.argv at import, so is not imported)
def _key(r):
    return f"{r['delta_GHz']:+.4f}|{r['target_eta']:.2f}"


def _scan_of(src):
    """(rows, device, settings) from a scan HDF5."""
    from snail_solver.h5_io import load_doc
    d = load_doc(src)
    scan = d.get("scan") or d
    return scan.get("rows", []), scan.get("device"), (scan.get("settings") or {})


def _one(job):
    import warnings
    warnings.filterwarnings("ignore")
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up_sweep import score_gate
    r, dev, levels, variant, bare = job
    chirp = [float(x) for x in r["chirp"]["coeffs_GHz"]]
    op = dict(r["operating_point"])
    if variant == "bare":
        op.update(t_g_ns=bare["t_g_ns"], amp_scale=bare["amp_scale"])
    cfg = config_at_wp(dev, r["w_p_GHz"], branch=r["branch"], levels=int(levels),
                       chirp_coeffs_GHz=chirp)
    t0 = time.perf_counter()
    s = score_gate(cfg, op, chirp if variant == "chirp" else [], drag_channels=None,
                   refit_length=False)
    return {"key": _key(r), "w_p_GHz": r["w_p_GHz"], "variant": variant,
            "levels": int(levels), "F_avg": s["F_avg"], "leakage": s["leakage"],
            "transfer": s["transfer"], "t_g_ns": s["t_g_ns"],
            "amp_scale": s["amp_scale"], "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("scans")
    ap.add_argument("curves")
    ap.add_argument("--levels", type=int, default=24)
    ap.add_argument("--lo", type=float, default=1.5)
    ap.add_argument("--hi", type=float, default=2.0)
    ap.add_argument("--stride", type=int, default=5, help="MHz between columns")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    curves = {_key(r): r for r in json.load(open(a.curves))}
    rows, dev = {}, None
    for src in a.scans.split(","):
        rs, dev, _ = _scan_of(src)
        rows.update({_key(r): r for r in rs if r.get("ok")})
    pick = []
    for k, r in sorted(rows.items(), key=lambda kv: kv[1]["w_p_GHz"]):
        mhz = round(r["w_p_GHz"] * 1e3)
        c = curves.get(k)
        if (a.lo - 1e-9 <= r["w_p_GHz"] <= a.hi + 1e-9 and mhz % a.stride == 0
                and c and c.get("ok") and (c.get("traces") or {}).get("bare")):
            pick.append((r, c["traces"]["bare"]))
    pick = pick[i::n]
    jobs = [(r, dev, a.levels, v, b) for r, b in pick for v in ("chirp", "bare")]
    print(f"{len(pick)} columns x 2 pulses at {a.levels} levels (shard {a.shard}), "
          f"{a.workers} workers", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        futs = {ex.submit(_one, j): j for j in jobs}
        for fu in as_completed(futs):
            try:
                o = fu.result()
            except Exception as exc:                     # log and keep going
                j = futs[fu]
                print(f"w_p={j[0]['w_p_GHz']:.3f} {j[3]} FAILED: {exc!r}", flush=True)
                continue
            f.write(json.dumps(o) + "\n")
            f.flush()
            print(f"w_p={o['w_p_GHz']:.3f} {o['variant']:5s} 1-F={1 - o['F_avg']:.3e} "
                  f"leak={o['leakage']:.3e} ({o['seconds']:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
