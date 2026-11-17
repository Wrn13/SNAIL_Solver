"""Leakage vs w_p at the optimal g4 of each coupler model (2026-11-16).

Optimum = the g4 row with the most pump frequencies where the uncalibrated |eta| = 2 gate leaks
< 0.01 (compare_good_counts.md): current (Duffing transmon) model g4 = 2.90 MHz, transmon-quartic
model g4 = 2.45 MHz. One panel per optimum, both models drawn in each, valid stretches shaded.

    plot_kf_g4_optima.py [--cur DIR] [--tq DIR] [--g4 2.90,2.45,3.54]
writes TQ/figs/optima_leak.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_kf_g4_valid as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cur", default="results/g4_scan/kf_g4_scan_eta2_2026-11-10")
ap.add_argument("--tq", default="results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12")
ap.add_argument("--g4", default="2.90,2.45,3.54")
ap.add_argument("--good", type=float, default=1e-2)
a = ap.parse_args()
models = [("Duffing transmon (current)", P.load(a.cur), "#2a78d6"),
          ("transmon-quartic", P.load(a.tq), "#d6542a")]
g4s = [float(x) for x in a.g4.split(",")]
note = {2.90: "optimum of the Duffing-transmon model", 2.45: "optimum of the transmon-quartic model",
        3.54: "Kerr-free point (K = 0)"}
import matplotlib.colors as mcolors  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
CAT_COL = ["#ffffff", "#9a9a9a", "#2a78d6", "#d6542a"]     # neither, both, only Duffing, only TQ
fig = plt.figure(figsize=(17, 5.0 * len(g4s)))
gs = fig.add_gridspec(3 * len(g4s), 1, height_ratios=[1, 0.07, 0.3] * len(g4s), hspace=0.0)
for r, g4 in enumerate(g4s):
    ax = fig.add_subplot(gs[3 * r])
    sx = fig.add_subplot(gs[3 * r + 1], sharex=ax)
    ok = {}
    for name, data, c in models:
        row = data[g4]
        w = np.array(sorted(row))
        L = np.maximum(np.array([row[x][0] for x in w]), 1e-6)
        ok[name] = L < a.good
        ax.semilogy(w, L, color=c, lw=0.9, label=f"{name}: {ok[name].sum()} of {len(w)} valid")
    o_cur, o_tq = ok[models[0][0]], ok[models[1][0]]
    cat = np.where(o_cur & o_tq, 1, np.where(o_cur, 2, np.where(o_tq, 3, 0)))
    ew = np.r_[w - 0.0005, w[-1] + 0.0005]
    sx.pcolormesh(ew, [0, 1], cat[None, :], cmap=mcolors.ListedColormap(CAT_COL), vmin=-0.5,
                  vmax=3.5, shading="flat", rasterized=True)
    sx.set_yticks([])
    sx.set_ylabel("valid", rotation=0, ha="right", va="center", fontsize=9)
    for sp in sx.spines.values():
        sp.set_color("#888")
    ax.axhline(a.good, color="k", ls="--", lw=1)
    ax.set_ylim(1e-6, 1.5)
    ax.set_ylabel("leakage")
    ax.set_title(f"g4 = {g4:.2f} MHz  —  {note.get(g4, '')}", loc="left", fontsize=11, pad=4)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9, frameon=False)
    ax.grid(alpha=0.3, which="major")
    plt.setp(ax.get_xticklabels(), visible=False)
sx.set_xlabel("ω_p (GHz)")
sx.set_xlim(0.0, 2.0)
sx.legend(handles=[Patch(color=CAT_COL[1], label="valid in both"),
                    Patch(color=CAT_COL[2], label="valid only in Duffing transmon"),
                    Patch(color=CAT_COL[3], label="valid only in transmon-quartic")],
           loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -2.2))
fig.suptitle("Uncalibrated gate leakage vs pump frequency at the optimal g4 of each model "
             f"(|η| = 2.0, 16 coupler levels; dashed: leakage = {a.good:g}; strip under each panel: where ω_p is valid)",
             fontsize=11)
fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.07)
pth = os.path.join(a.tq, "figs", "optima_leak.png")
fig.savefig(pth, dpi=120, bbox_inches="tight")
print(pth)
