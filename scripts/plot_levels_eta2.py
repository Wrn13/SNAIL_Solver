"""Coupler-level convergence at |eta| = 2.0 (Kerr-free), from levels_convergence.py --eta 2.0.

Two panels vs coupler levels, error against the 28-level run:
  left   leakage error |leak(L) - leak(28)| / max(leak(28), 1e-6)
  right  transfer error |T(L) - T(28)|
Thin grey: each test point. Black: the worst over the points that count. Dashed orange: the
3 w_p ~ w_s coupler-heating points (n_c ~ 6-8, broken gates), shown but excluded.

Usage:  plot_levels_eta2.py [DIR]   (default results/levels/levels_convergence_eta2_2026-11-06)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REF = 28
HEATING = {1.570, 1.618}
FLOOR = 1e-8


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/levels/levels_convergence_eta2_2026-11-06"
    runs = {}
    for line in open(os.path.join(out, "kerrfree.jsonl")):
        r = json.loads(line)
        runs.setdefault(round(r["w_p_GHz"], 3), {})[r["levels"]] = r
    keep = [w for w in runs if w not in HEATING]
    Ls = sorted({n for v in runs.values() for n in v if n != REF})

    def err(v, n, key):
        a, b = v[n][key], v[REF][key]
        return abs(a - b) / max(b, 1e-6) if key == "leak" else abs(a - b)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, key, title in ((axes[0], "leak", "leakage: relative error vs 28 levels"),
                           (axes[1], "transfer", "transfer: absolute error vs 28 levels")):
        for w, v in sorted(runs.items()):
            ns = [n for n in Ls if n in v]
            y = np.maximum([err(v, n, key) for n in ns], FLOOR)
            if w in HEATING:
                ax.semilogy(ns, y, color="#eb6834", ls="--", lw=1.4, marker="o", ms=4, zorder=3)
            else:
                ax.semilogy(ns, y, color="0.75", lw=0.9, marker="o", ms=2.5, zorder=2)
        wl, wy, full = [], [], []
        for n in Ls:
            e = [err(runs[w], n, key) for w in keep if n in runs[w]]
            if e:
                wl.append(n)
                wy.append(max(max(e), FLOOR))
                full.append(len(e) == len(keep))
        wl, wy, full = np.array(wl), np.array(wy), np.array(full)
        ax.semilogy(wl, wy, color="0.1", lw=2.2, zorder=4)
        ax.scatter(wl[full], wy[full], color="0.1", s=36, zorder=5)
        ax.scatter(wl[~full], wy[~full], facecolor="white", edgecolor="0.1", s=36, zorder=5)
        for y, lab in ((1e-2, "1 %"), (1e-3, "0.1 %")) if key == "leak" else ((1e-2, "0.01"),):
            ax.axhline(y, color="0.45", ls=":", lw=1)
            ax.text(Ls[-1] + 0.3, y * 1.15, lab, fontsize=8, color="0.35", ha="right")
        ax.axvline(16, color="#2a78d6", lw=1.2, alpha=0.6, zorder=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("coupler levels")
        ax.set_xticks(Ls + [REF])
        ax.set_xlim(Ls[0] - 0.5, REF + 0.5)
        ax.set_ylim(FLOOR * 0.7, 3)
        ax.grid(True, color="0.92", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].text(16.2, 1.2, "16 levels", color="#2a78d6", fontsize=9)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="0.1", lw=2.2, marker="o", ms=6,
                label=f"worst of {len(keep)} points (open marker: not all run yet)"),
         Line2D([], [], color="0.75", lw=0.9, marker="o", ms=3, label="each test point"),
         Line2D([], [], color="#eb6834", ls="--", lw=1.4, marker="o", ms=4,
                label="1.570, 1.618 GHz: 3ω_p ≈ ω_s heating (excluded)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Kerr-free coupler, |η| = 2.0 (uncalibrated, t_g = 69 ns): "
                 "how many coupler levels are needed", fontsize=11, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    path = os.path.join(out, "figs", "levels_eta2.png")
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    main()
