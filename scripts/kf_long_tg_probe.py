"""Does a gate-length cap of 3 t_g0 (instead of 2) fix the 0.9-1.1 GHz window? (2026-11-17)

In calib_kf_eta2_0.900_1.100GHz_2026-11-16 almost every column's length scan railed at
1.975 t_g0 (137 ns) with the transfer still rising (tune_up.length_rabi caps its extension at
max_t_g_factor = 2). This re-scores chosen columns at their OWN calibrated operating point
(pump offset, ridge chirp, |eta| = 2 held fixed via fixed_eta_amp_scale), refitting only the
length on a grid tg_lo..tg_hi x t_g0 (default 1.9..3.0), with the same scorer the pipeline
uses (tune_up_sweep.score_gate: QuTiP, 16 coupler levels, virtual-Z fitted F_avg).
The chirp and offset are NOT re-calibrated: at fixed peak |eta| they are t_g-independent by
construction (tune_up module docstring), so only the length changes.

eps_incoherent is the pass-A value scaled by t_g (it is linear in t_g/T_eff, T_eff = 12.5 us).

    kf_long_tg_probe.py [--cols 0.92,0.94,1.0,1.05,1.1] [--tg-lo 1.9 --tg-hi 3.0 --tg-points 12]
writes CAL/long_tg_probe/col_<w_p>.json and summary.md
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
CAL = "results/calibrated/calib_kf_eta2_0.900_1.100GHz_2026-11-16"
DEVICE = "devices/6Gate4.7SNAIL_kerrfree.json"


def column(w_p):
    for f in glob.glob(os.path.join(CAL, "passA_fine", "columns", "col_*_eta2.json")):
        d = json.load(open(f))
        if abs(d["w_p_GHz"] - w_p) < 1e-6:
            return d
    raise SystemExit(f"no pass-A column at w_p = {w_p}")


def run(job):
    w_p, a = job
    from snail_solver.device_utils import load_device
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up_sweep import score_gate
    col = column(w_p)
    rec = col["operating_point"]
    chirp = [float(c) for c in rec["chirp_coeffs_GHz"]]
    cfg = config_at_wp(load_device(DEVICE), w_p, branch=col["branch"],
                       levels=int(col["coupler_levels"]), chirp_coeffs_GHz=chirp)
    t0 = time.time()
    s = score_gate(cfg, rec, chirp, refit_length=True, tg_lo=a.tg_lo, tg_hi=a.tg_hi,
                   tg_points=a.tg_points, drag_channels=None)
    eps0 = col["coherence"]["eps_incoherent"] * s["t_g_ns"] / col["coherence"]["t_g_ns"]
    out = {"w_p_GHz": w_p, "t_g0_ns": col["t_g0_ns"], "probe": s,
           "t_g_over_t_g0": s["t_g_ns"] / col["t_g0_ns"],
           "infidelity_coherent": 1 - s["F_avg"], "eps_incoherent": eps0,
           "infidelity_total_approx": 1 - s["F_avg"] + eps0,
           "passA": {"t_g_ns": rec["t_g_ns"], "F_avg": col["fidelity"]["F_avg"],
                     "transfer": col["fidelity"]["transfer"],
                     "infidelity_coherent": col["infidelity_coherent"],
                     "infidelity_total": col["infidelity_total"]},
           "grid": [a.tg_lo, a.tg_hi, a.tg_points], "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(a.out, f"col_{w_p:.3f}.json"), "w"), indent=1,
              default=float)
    print(f"w_p {w_p:.3f}: t_g {s['t_g_ns']:.1f} ns ({out['t_g_over_t_g0']:.2f} t_g0) "
          f"T {s['transfer']:.3f} 1-F {out['infidelity_coherent']:.4f} "
          f"total~{out['infidelity_total_approx']:.4f}  ({out['seconds']:.0f} s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", default="0.92,0.94,1.0,1.05,1.1")
    ap.add_argument("--tg-lo", type=float, default=1.9)
    ap.add_argument("--tg-hi", type=float, default=3.0)
    ap.add_argument("--tg-points", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(CAL, "long_tg_probe"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cols = [float(x) for x in a.cols.split(",")]
    with Pool(len(cols)) as p:
        res = p.map(run, [(w, a) for w in cols])
    lines = ["| w_p (GHz) | t_g pass A → probe (ns) | transfer | coherent 1−F | total 1−F (≈) |",
             "|---|---|---|---|---|"]
    for r in sorted(res, key=lambda r: r["w_p_GHz"]):
        A = r["passA"]
        lines.append(f"| {r['w_p_GHz']:.3f} | {A['t_g_ns']:.0f} → {r['probe']['t_g_ns']:.0f} "
                     f"({r['t_g_over_t_g0']:.2f} t_g0) | {A['transfer']:.3f} → "
                     f"{r['probe']['transfer']:.3f} | {A['infidelity_coherent']:.4f} → "
                     f"{r['infidelity_coherent']:.4f} | {A['infidelity_total']:.4f} → "
                     f"{r['infidelity_total_approx']:.4f} |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
