"""Coupler multiphoton resonances k w_p ~ n w_s, read off the precomputed Floquet map.

Per pump in floquet_wide_map.py's output (9 levels, 2 MHz, |eta| <= 2.2) and per coupler
process |000> -> |00n> (n = 1..N_MAX) with k pump photons, the windowed diabatic beat
Delta(|eta|) = E_00n - E_000 - k w_p is followed from |eta| = 0 to ETA_PK. The pulse
sweeps through the resonance wherever Delta changes sign on that ramp, at |eta|*; runs of
such pumps make one BAND per (n, k): the pumps a pulse peaking at ETA_PK crosses. Also
kept: w0, the pump where Delta(0) = 0 (the drive-free resonance, the band's edge on the
side the Stark shift moves away from).

Only beats the window still holds are used (captured >= CAPTURE_MIN on both states); n
is capped at 3 because 9 levels hold |00n> only for n <= 4 (cutoff - 5).
Nothing is recomputed -- the map's stored diabatic energies are read.

Usage:  coupler_resonances.py [MAP_DIR] [OUT_JSON] [--eta-pk 1.0]
        (default results/floquet/floquet_wide_2026-10-28 -> MAP_DIR/coupler_resonances.json)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import floquet_branch_map as M  # noqa: E402

N_MAX = 3
CAPTURE_MIN = 0.5
K_MAX = 40


def scan(path, eta_pk):
    tr = M.load(path)
    eta = np.asarray(tr["eta"])
    m = eta <= eta_pk + 1e-9
    wp = float(tr["w_p_GHz"])
    e0 = np.asarray(tr["diabatic_GHz"]["000"])[m]
    c0 = np.asarray(tr["captured"]["000"])[m]
    out = []
    for n in range(1, N_MAX + 1):
        key = "00" + str(n)
        en = np.asarray(tr["diabatic_GHz"][key])[m]
        ok = np.minimum(c0, np.asarray(tr["captured"][key])[m]) >= CAPTURE_MIN
        raw = en - e0
        for k in range(1, K_MAX + 1):
            d = raw - k * wp
            if not ok.all():
                d = np.where(ok, d, np.nan)
            s = np.sign(d)
            hit = np.nonzero(s[1:] * s[:-1] < 0)[0]
            if hit.size:
                i = int(hit[0])
                es = eta[m][i] - d[i] * (eta[m][i + 1] - eta[m][i]) / (d[i + 1] - d[i])
                out.append(dict(n=n, k=k, w_p_GHz=wp, eta_star=float(es),
                                D0_MHz=float(1e3 * d[0]), Dpk_MHz=float(1e3 * d[-1])))
    return out


def bands(hits, step):
    """Contiguous runs of pumps per (n, k)."""
    out = []
    for n, k in sorted({(h["n"], h["k"]) for h in hits}):
        hs = sorted((h for h in hits if h["n"] == n and h["k"] == k), key=lambda h: h["w_p_GHz"])
        run = [hs[0]]
        for h in hs[1:] + [None]:
            if h is not None and h["w_p_GHz"] - run[-1]["w_p_GHz"] <= 1.5 * step:
                run.append(h)
                continue
            w = [r["w_p_GHz"] for r in run]
            j = int(np.argmin([abs(r["D0_MHz"]) for r in run]))
            out.append(dict(n=n, k=k, lo_GHz=min(w), hi_GHz=max(w), n_pumps=len(run),
                            w0_GHz=run[j]["w_p_GHz"],
                            eta_star=[round(r["eta_star"], 3) for r in run],
                            w_p=[r["w_p_GHz"] for r in run]))
            if h is not None:
                run = [h]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map_dir", nargs="?", default="results/floquet/floquet_wide_2026-10-28")
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--eta-pk", type=float, default=1.0)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.map_dir, "levels9", "d*.npz")))
    hits = [h for p in files for h in scan(p, a.eta_pk)]
    b = bands(hits, 0.002)
    out = a.out or os.path.join(a.map_dir, "coupler_resonances.json")
    with open(out, "w") as f:
        json.dump({"source": os.path.abspath(a.map_dir), "eta_pk": a.eta_pk, "levels": 9,
                   "note": "bands of w_p where a pulse peaking at eta_pk crosses "
                           "k w_p = E_00n - E_000 (|000> -> |00n>, k photons)",
                   "bands": b}, f)
    for x in b:
        print(f"n={x['n']} k={x['k']:2d}: {x['lo_GHz']:.3f}-{x['hi_GHz']:.3f} GHz "
              f"({x['n_pumps']} pumps), drive-free resonance ~{x['w0_GHz']:.3f}")
    print(f"{len(b)} bands -> {out}")


if __name__ == "__main__":
    main()
