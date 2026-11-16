"""Uncalibrated leakage with vs without a Floquet-predicted chirp (2026-11-12, user request).

Kerr-free device (g4 = 3.54 MHz), |eta| = 2.0, 16 coupler levels, the uncalibrated sin^3 pulse
(t_g0 = 69.4 ns, amp 1) of the g4 scan, over the calibrated run's range w_p = 1.500..2.000 GHz:

  1. Floquet v3 ridge D(|eta|) per w_p (scripts/floquet_ridge.py), on a CPU pool;
     flag = min captured weight < 0.2 (the validated failure flag);
  2. chirp delta(t) = D(|eta(t)|) on the pulse, fitted with Legendre polynomials in
     u = 2t/t_g - 1 (degree 8, as the calibration's chirp_coeffs_GHz);
  3. the GPU sweep with that chirp (scripts/leak_sweep_gpu.py), nothing else changed;
  4. comparison with the unchirped rows (g4_scan/kf_g4_scan_eta2_2026-11-10/g4_3p54) and with
     the real calibration (calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06 pass A).

    floquet_chirp_compare.py OUT [--workers 60] [--stage all|ridge|sweep|compare]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEVICE = "results/g4_scan/kf_g4_scan_eta2_2026-11-10/g4_3p54/device.json"
if not os.path.exists(DEVICE):                       # before the g4_scan/ move
    DEVICE = "results/g4_scan/kf_g4_scan_eta2_2026-11-10/g4_3p54/device.json"
UNCHIRPED = os.path.dirname(DEVICE)
CALIB = "results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06"
WPS = [round(1.500 + 0.001 * k, 3) for k in range(501)]
FLAG = 0.2


def ridge_one(wp):
    import leak_sweep_gpu as G
    from floquet_ridge import ridge
    from numpy.polynomial import legendre as Lg
    p = G.prepare(DEVICE, wp, 2.0, 16)
    cpl, t_g = p["cpl"], p["t_g"]
    e, D, info = ridge(cpl, wp)
    cap = float(np.min(np.minimum(info["captured_plus"], info["captured_minus"])))
    t = np.linspace(0.0, t_g, 401)
    eta_t = np.abs(np.asarray(cpl._eta_at(cpl._pump_tones[0], t), dtype=complex))
    delta = np.interp(eta_t, e, D) * 1e-3                        # GHz
    u = 2 * t / t_g - 1
    c = Lg.legfit(u, delta, 8)
    resid = float(np.sqrt(np.mean((Lg.legval(u, c) - delta) ** 2)) * 1e3)
    return wp, {"eta": e.tolist(), "D_MHz": list(map(float, D)), "min_captured": cap,
                "flag": cap < FLAG, "chirp_coeffs_GHz": c.tolist(), "fit_resid_MHz": resid,
                "peak_eta": float(eta_t.max())}


def stage_ridge(out, workers):
    path = os.path.join(out, "floquet_ridges.json")
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [w for w in WPS if f"{w:.3f}" not in done]
    print(f"ridges: {len(todo)} to compute on {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(ridge_one, w) for w in todo]
        for k, f in enumerate(as_completed(futs)):
            wp, r = f.result()
            done[f"{wp:.3f}"] = r
            if k % 25 == 0 or k == len(futs) - 1:
                json.dump(done, open(path, "w"))
                print(f"  {k + 1}/{len(futs)}", flush=True)
    json.dump(done, open(path, "w"))
    return done


def stage_sweep(out, ridges):
    jobs = {"eta": 2.0, "levels": 16,
            "groups": [{"device": DEVICE, "out": os.path.join(out, "chirped"), "wp": WPS,
                        "chirps": {k: v["chirp_coeffs_GHz"] for k, v in ridges.items()}}]}
    jp = os.path.join(out, "jobs_chirped.json")
    json.dump(jobs, open(jp, "w"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, os.path.join(HERE, "leak_sweep_gpu.py"), "--jobs", jp,
           "--batch", "64", "--cr", "0.3"]
    subprocess.run([os.path.join(HERE, "provenance.sh"), out, "chirped_gpu", "--",
                    " ".join(cmd)], check=True)
    with open(os.path.join(out, "chirped_gpu.log"), "w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def rows(pattern):
    d = {}
    for f in glob.glob(pattern):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                d[round(r["w_p_GHz"], 3)] = r
    return d


def stage_compare(out, ridges):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    un = rows(os.path.join(UNCHIRPED, "s*of*.jsonl"))
    ch = rows(os.path.join(out, "chirped", "s*of*.jsonl"))
    cal = {}
    for f in glob.glob(f"{CALIB}/*/passA_fine/columns/col_*_eta2.json"):
        if "lo_passC" in f:
            continue
        d = json.load(open(f))
        if d.get("fidelity"):
            cal[round(d["w_p_GHz"], 3)] = d["fidelity"]
    w = np.array([x for x in WPS if x in un and x in ch])
    Lu = np.array([un[x]["leak"] for x in w]); Lc = np.array([ch[x]["leak"] for x in w])
    Tu = np.array([un[x]["transfer"] for x in w]); Tc = np.array([ch[x]["transfer"] for x in w])
    flag = np.array([ridges[f"{x:.3f}"]["flag"] for x in w])
    heat = (w >= 1.55) & (w <= 1.63)
    S = ["Uncalibrated sin^3 pulse, Kerr-free, |eta| 2.0, 16 levels: no chirp vs Floquet v3 chirp",
         f"{len(w)} w_p (1 MHz); Floquet-flagged (min captured < {FLAG}): {int(flag.sum())}; "
         f"heating band 1.55-1.63 excluded from the stats below", ""]
    for name, m in (("all (no heating band)", ~heat), ("Floquet OK", ~heat & ~flag),
                    ("Floquet flagged", ~heat & flag)):
        if not m.any():
            continue
        r = np.log10(np.maximum(Lc[m], 1e-9) / np.maximum(Lu[m], 1e-9))
        S.append(f"{name}: n {m.sum()}")
        S.append(f"  leakage: median no-chirp {np.median(Lu[m]):.2e} -> chirped {np.median(Lc[m]):.2e}; "
                 f"log10 ratio median {np.median(r):+.2f} (IQR {np.percentile(r, 25):+.2f}..{np.percentile(r, 75):+.2f})")
        for th in (1e-3, 1e-2):
            S.append(f"  leak < {th:g}: no-chirp {int((Lu[m] < th).sum())}, chirped {int((Lc[m] < th).sum())}")
        S.append(f"  transfer: median {np.median(Tu[m]):.3f} -> {np.median(Tc[m]):.3f}; "
                 f"> 0.9: {int((Tu[m] > 0.9).sum())} -> {int((Tc[m] > 0.9).sum())}; "
                 f"> 0.99: {int((Tu[m] > 0.99).sum())} -> {int((Tc[m] > 0.99).sum())}")
    wc = np.array([x for x in w if x in cal and not (1.55 <= x <= 1.63)])
    if wc.size:
        lu = np.array([un[x]["leak"] for x in wc]); lc = np.array([ch[x]["leak"] for x in wc])
        lk = np.array([cal[x]["leakage"] for x in wc])
        tk = np.array([cal[x]["transfer"] for x in wc]); tc = np.array([ch[x]["transfer"] for x in wc])
        def agree(a, b, th):
            return float(np.mean((a < th) == (b < th)))
        def rank(a, b):
            return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
        S += ["", f"vs the real calibration (pass A, {wc.size} columns):",
              f"  leakage rank corr with calibrated: no-chirp {rank(lu, lk):.2f}, chirped {rank(lc, lk):.2f}",
              f"  agree on leak < 1e-2: no-chirp {agree(lu, lk, 1e-2):.0%}, chirped {agree(lc, lk, 1e-2):.0%}; "
              f"< 1e-3: {agree(lu, lk, 1e-3):.0%}, {agree(lc, lk, 1e-3):.0%}",
              f"  median |log10(leak / leak_cal)|: no-chirp {np.median(np.abs(np.log10(np.maximum(lu,1e-9)/np.maximum(lk,1e-9)))):.2f}, "
              f"chirped {np.median(np.abs(np.log10(np.maximum(lc,1e-9)/np.maximum(lk,1e-9)))):.2f}",
              f"  transfer: calibrated median {np.median(tk):.3f}, chirped-uncalibrated {np.median(tc):.3f}"]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    ax = axes[0]
    ax.semilogy(w, np.maximum(Lu, 1e-7), color="#888888", lw=0.9, label="no chirp")
    ax.semilogy(w, np.maximum(Lc, 1e-7), color="#c0392b", lw=0.9, label="Floquet v3 chirp")
    if cal:
        wk = sorted(cal)
        ax.semilogy(wk, [max(cal[x]["leakage"], 1e-7) for x in wk], ".", color="#2a78d6", ms=4,
                    label="real calibration (pass A)")
    ax.set_ylabel("leakage")
    ax.set_ylim(1e-6, 1.5)
    axes[1].plot(w, Tu, color="#888888", lw=0.9, label="no chirp")
    axes[1].plot(w, Tc, color="#c0392b", lw=0.9, label="Floquet v3 chirp")
    if cal:
        axes[1].plot(wk, [cal[x]["transfer"] for x in wk], ".", color="#2a78d6", ms=4,
                     label="real calibration (pass A)")
    axes[1].set_ylabel("transfer |⟨010|U|100⟩|²")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("ω_p (GHz)")
    for a in axes:
        a.axvspan(1.55, 1.63, color="0.88", zorder=0)
        for x in w[flag]:
            a.axvspan(x - 0.0005, x + 0.0005, color="#f3d27a", alpha=0.5, lw=0, zorder=0)
        a.grid(True, color="0.92", lw=0.6)
    axes[0].legend(loc="lower left", fontsize=9, frameon=False)
    fig.suptitle("Uncalibrated sin³ gate (Kerr-free, |η| = 2.0, 69.4 ns): no chirp vs Floquet-predicted "
                 "chirp\n(grey band: coupler heating; yellow: Floquet-flagged ω_p)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    fig.savefig(os.path.join(out, "figs", "chirp_vs_nochirp.png"), dpi=140)
    print("->", os.path.join(out, "figs", "chirp_vs_nochirp.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ridges = (stage_ridge(a.out, a.workers) if a.stage in ("all", "ridge")
              else json.load(open(os.path.join(a.out, "floquet_ridges.json"))))
    if a.stage in ("all", "sweep"):
        stage_sweep(a.out, ridges)
    if a.stage in ("all", "compare"):
        stage_compare(a.out, ridges)


if __name__ == "__main__":
    main()
