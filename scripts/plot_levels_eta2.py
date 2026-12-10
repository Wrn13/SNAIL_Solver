"""Coupler-level convergence at |eta| = 2.0 (Kerr-free), from levels_convergence.py --eta 2.0.

Three panels vs coupler levels N, each error taken against the 28-level reference run:
  left    leakage, relative    |leak(N) - leak(28)| / max(leak(28), 1e-6)   (> 1: N over-leaks 2x+)
  middle  leakage, absolute    |leak(N) - leak(28)|
  right   transfer, absolute   |T(N) - T(28)|
Summary of the test points that count (outside the 3 w_p ~ w_s coupler-heating band): grey band =
their full spread, thin line = median, bold line = worst. The two heating points (n_c ~ 6-8,
broken gates) are left out of the figure (state that in the caption). Dotted line: the 1e-3
tolerance; blue marker: the 16 levels chosen for the calibration, with its worst-case errors.

Usage:  plot_levels_eta2.py [DIR]   (default results/levels/levels_convergence_eta2_2026-11-06)
        -> DIR/figs/levels_eta2.png / .pdf
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REF = 28
CHOSEN = 16
TOL = 1e-3
HEATING = (1.570, 1.618)
FLOOR = 1e-8
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BAND, MED, WORST = "#c9c8c3", "#7a7975", "#0b0b0b"
CHOSEN_C = "#2a78d6"


def err(v, n, key, rel):
    a, b = v[n][key], v[REF][key]
    e = abs(a - b) / max(b, 1e-6) if rel else abs(a - b)
    return max(e, FLOOR)


def sci(x):
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/levels/levels_convergence_eta2_2026-11-06"
    runs = {}
    for line in open(os.path.join(out, "kerrfree.jsonl")):
        r = json.loads(line)
        runs.setdefault(round(r["w_p_GHz"], 3), {})[r["levels"]] = r
    keep = sorted(w for w in runs if w not in HEATING)
    Ls = sorted({n for v in runs.values() for n in v if n != REF})
    missing = [(w, n) for w in runs for n in Ls + [REF] if n not in runs[w]]
    assert not missing, f"incomplete run, missing (w_p, N): {missing[:5]}"

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "mathtext.fontset": "dejavusans", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True)
    # (key, relative?, title, y label, y max)
    panels = (("leak", True, "(a) Leakage, Relative Error",
               r"$|L_N - L_{28}| \,/\, L_{28}$", 2e2),
              ("leak", False, "(b) Leakage, Absolute Error", r"$|L_N - L_{28}|$", 2),
              ("transfer", False, "(c) Transfer, Absolute Error", r"$|T_N - T_{28}|$", 2))
    x = np.array(Ls)
    for ax, (key, rel, name, ylab, ymax) in zip(axes, panels):
        E = np.array([[err(runs[w], n, key, rel) for n in Ls] for w in keep])   # points x levels
        ax.fill_between(x, E.min(0), E.max(0), color=BAND, alpha=0.55, lw=0, zorder=1)
        ax.plot(x, np.median(E, 0), color=MED, lw=1.0, zorder=3)
        ax.plot(x, E.max(0), color=WORST, lw=1.6, marker="o", ms=3.2, zorder=4)
        ax.axhline(TOL, color=INK2, lw=0.7, ls=":", zorder=2)
        ax.axvline(CHOSEN, color=CHOSEN_C, lw=0.8, alpha=0.7, zorder=0)
        worst = E.max(0)[Ls.index(CHOSEN)]
        ax.plot(CHOSEN, worst, "o", ms=6.5, mfc="none", mec=CHOSEN_C, mew=1.0, zorder=5)
        ax.text(CHOSEN + 0.4, ymax / 3, f"$N = {CHOSEN}$\nworst {sci(worst)}", fontsize=6.5,
                color=CHOSEN_C, va="top", ha="left")
        ax.set_title(name, fontsize=8, loc="left", pad=6)
        ax.set_ylabel(ylab, labelpad=2)
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.6, ymax)
        ax.set_yticks([10.0 ** p for p in range(-8, int(np.log10(ymax)) + 1, 2)])
        ax.set_xticks(Ls[::2] + [Ls[-1]])
        ax.set_xlim(Ls[0] - 0.5, Ls[-1] + 0.5)
        ax.grid(True, which="major", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlabel("Coupler Levels $N$ (reference: $N = 28$)")
    axes[0].text(Ls[-1], TOL * 1.4, f"tolerance $10^{{{int(np.log10(TOL))}}}$",
                 fontsize=6.5, color=INK2, va="bottom", ha="right")
    h = [Line2D([], [], color=WORST, lw=1.6, marker="o", ms=3.2,
                label=f"Worst of {len(keep)} points"),
         Line2D([], [], color=MED, lw=1.0, label="Median"),
         Patch(color=BAND, alpha=0.55, lw=0, label="Range")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3,
               frameon=False, fontsize=7.5, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    stem = os.path.join(out, "figs", "levels_eta2")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    print(stem + ".pdf/.png")


if __name__ == "__main__":
    main()
