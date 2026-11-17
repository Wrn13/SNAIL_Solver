"""The coupler third-harmonic band at peak |eta| = 1.0, 1.5 and 2.0 (2026-11-16).

Leakage of the uncalibrated gate, w_p 1.40-1.75 GHz x g4 0-6 MHz, one panel per peak |eta|
(1.0 and 1.5 from scripts/kf_g4_eta_strip.sh; 2.0 from the g4 scan, same g4 rows), with the
drive-free lines w_s/3 (coupler third harmonic), (w_a + alpha)/2 and w_a/2 (dressed, from
OUT_SCAN/figs/first_order_spectra.pkl). The band should close in on the w_s/3 line as |eta|
drops if its bend at |eta| = 2 is the pulse's Stark shift.

    plot_kf_g4_eta_strip.py [OUT] [--scan results/g4_scan/kf_g4_scan_eta2_2026-11-10]
writes OUT/figs/eta_strip.png
"""
import argparse
import glob
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W0, W1 = 1.400, 1.750


def rows(dirs):
    data = {}
    for d in dirs:
        g4 = float(os.path.basename(d).split("_")[1].replace("p", "."))
        for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                w = round(r["w_p_GHz"], 3)
                if W0 - 1e-9 <= w <= W1 + 1e-9:
                    data.setdefault(g4, {})[w] = r["leak"]
    return data


def grid(data, g4s):
    wv = np.round(np.arange(W0, W1 + 1e-9, 0.001), 3)
    Z = np.full((len(g4s), len(wv)), np.nan)
    for i, g in enumerate(g4s):
        for j, w in enumerate(wv):
            v = data.get(g, {}).get(w)
            if v is not None:
                Z[i, j] = max(v, 1e-6)
    return wv, Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="results/g4_scan/kf_g4_eta_strip_2026-11-16")
    ap.add_argument("--scan", default="results/g4_scan/kf_g4_scan_eta2_2026-11-10")
    a = ap.parse_args()
    g4s = [round(0.25 * k, 2) for k in range(25)]
    panels = []
    for eta, sub in ((1.0, "eta1p0"), (1.5, "eta1p5")):
        panels.append((eta, rows(glob.glob(os.path.join(a.out, sub, "g4_*")))))
    scan_dirs = [os.path.join(a.scan, "g4_" + f"{g:.2f}".replace(".", "p")) for g in g4s]
    panels.append((2.0, rows([d for d in scan_dirs if os.path.isdir(d)])))

    lines = {}
    pk = os.path.join(a.scan, "figs", "first_order_spectra.pkl")
    if os.path.exists(pk):
        tab = pickle.load(open(pk, "rb"))
        for g4, specs in sorted(tab.items()):
            S = specs[len(specs) // 2]
            ws = S[(0, 0, 1)] - S[(0, 0, 0)]
            wa = S[(1, 0, 0)] - S[(0, 0, 0)]
            al = S[(2, 0, 0)] - 2 * S[(1, 0, 0)] + S[(0, 0, 0)]
            for name, v in (("ω_s/3", ws / 3), ("(ω_a+α)/2", (wa + al) / 2), ("ω_a/2", wa / 2)):
                lines.setdefault(name, []).append((g4, v))
    style = {"ω_s/3": ("#2ca7e0", "-"), "(ω_a+α)/2": ("#f2c12e", "--"), "ω_a/2": ("#3fd17a", "--")}

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5), sharey=True)
    eg = np.r_[g4s[0] - 0.125, np.array(g4s) + 0.125]
    for ax, (eta, data) in zip(axes, panels):
        wv, Z = grid(data, g4s)
        ew = np.r_[wv - 0.0005, wv[-1] + 0.0005]
        pm = ax.pcolormesh(ew, eg, Z, norm=mcolors.LogNorm(1e-4, 1), cmap="magma_r",
                           shading="flat", rasterized=True)
        for name, pts in lines.items():
            c, ls = style[name]
            g, w = zip(*pts)
            ax.plot(w, g, color=c, ls=ls, lw=1.8, label=name)
        n = int(np.isfinite(Z).sum())
        ax.set_title(f"peak |η| = {eta:.1f}   ({n} of {Z.size} points)")
        ax.set_xlim(W0, W1)
        ax.set_xlabel("ω_p (GHz)")
        ax.axhline(3.54, color="#2a78d6", ls=":", lw=1)
    axes[0].set_ylabel("g4 (MHz)")
    axes[0].set_yticks(np.arange(0, 6.01, 0.5))
    axes[0].legend(loc="lower left", fontsize=9, framealpha=0.8)
    fig.colorbar(pm, ax=axes, label="leakage", fraction=0.02, pad=0.01)
    fig.suptitle("Coupler third-harmonic band vs pulse amplitude: uncalibrated gate leakage, "
                 "16 coupler levels (lines: drive-free resonances)")
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    pth = os.path.join(a.out, "figs", "eta_strip.png")
    fig.savefig(pth, dpi=130, bbox_inches="tight")
    print(pth)


if __name__ == "__main__":
    main()
