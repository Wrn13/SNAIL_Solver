"""The infidelity-vs-detuning curve with the Floquet populations of its four marked spikes.

Companion to plot_spikes_floquet.py (same top panel, same markers 1-4, same map: 3
transmon levels, 12 coupler levels, FLOQUET_DIR/levels12). Below, per marker, the
population of the computational Floquet branch(es) of the marker's leak process vs
constant pump |eta|, split into
  computational: weight on the bare computational state(s) (|000>, or |100>+|010>),
  leak state:    weight on the marker's leak state |f>,
  other:         the rest (dressing by coupler photons and every other bare state).
For the |100>/|010> doublet the two branches are averaged (the populations of the
two-dimensional computational Floquet subspace, divided by two).

Usage:  plot_spikes_floquet_population.py SCAN_DIR FLOQUET_DIR OUT_STEM [MAP_SUBDIR]
MAP_SUBDIR: map under FLOQUET_DIR, default the 3-level one; q10_levels12 for 10 levels.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import floquet_branch_map as M  # noqa: E402
import plot_wide_curve as W  # noqa: E402
from plot_floquet_branches_q10 import FIGS, PROCESSES  # noqa: E402
from plot_spikes_floquet import ETA_PEAK, WIDTH_IN  # noqa: E402

MAP_DIR = ""              # the original 3-level map, FLOQUET_DIR/levels12

LEAK_COLOR = "#c8501e"
OTHER_COLOR = "#8d8d8d"


def populations(tr, ini, fin):
    """(computational, leak, other) populations of the computational branch(es) vs eta."""
    L = tr["labels"]
    comp = ["100", "010"] if ini == "doublet" else [ini]
    idx = [L.index(c) for c in comp]
    c = sum(np.asarray(tr["weights"][k])[:, idx] for k in comp).mean(axis=1)
    f = np.asarray(tr["weights"][fin])[:, idx].mean(axis=1)
    return c, f, np.clip(1.0 - c - f, 0.0, 1.0)


def main():
    scan, fdir, stem = sys.argv[1:4]
    sub = sys.argv[4] if len(sys.argv) > 4 else MAP_DIR
    d, ys, f_p0, eta = W.series(scan)
    W.style()
    fig = plt.figure(figsize=(WIDTH_IN, 0.74 * WIDTH_IN))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.8], hspace=0.55)
    gs = outer[1].subgridspec(1, 4, wspace=0.3)
    top = fig.add_subplot(outer[0])
    W.draw(top, d, ys, f_p0, [k for k, _, _ in W.SERIES], legend=False, best_note=False)
    top.legend(loc="lower right", ncol=3, frameon=False, fontsize=7, handlelength=1.6)
    axes = []
    for n, (fp, mcol) in enumerate(W.SPIKES, 1):
        delta = int(round((fp - f_p0) * 1e3))
        ini, fin, _k, label = PROCESSES[FIGS[delta]]
        tr = M.load(M.path_for(os.path.join(fdir, sub), 12, delta))
        c, f, o = populations(tr, ini, fin)
        ax = fig.add_subplot(gs[0, n - 1], sharey=axes[0] if axes else None)
        axes.append(ax)
        x = tr["eta"]
        ax.plot(x, c, color=W.INK, lw=1.4, label="Computational", zorder=5)
        ax.plot(x, f, color=LEAK_COLOR, lw=1.4, label="Leak state", zorder=4)
        ax.plot(x, o, color=OTHER_COLOR, lw=1.0, ls="--", label="Other", zorder=3)
        ax.axvline(ETA_PEAK, color=W.INK2, lw=0.6, ls=":")
        ax.set_xlim(0, x[-1])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1.0, 1.5])
        ax.grid(True, color=W.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel(r"Constant pump $|\eta|$", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if n > 1:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Population of\ncomputational branch", fontsize=7)
        ax.text(-0.02, 1.16, str(n), transform=ax.transAxes, color="white", fontsize=6.5,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc=mcol, ec="none"))
        ax.set_title(rf"$\omega_p/2\pi = {fp:.3f}$ GHz" + "\n" + label, fontsize=6)
        print(f"marker {n} (delta {delta:+d}): max leak-state population {f.max():.3f} "
              f"at |eta| {x[np.argmax(f)]:.2f}; at |eta|_peak {ETA_PEAK}: comp "
              f"{np.interp(ETA_PEAK, x, c):.3f}, leak {np.interp(ETA_PEAK, x, f):.3f}")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0))
    for ax, tag in ((top, "a"), (axes[0], "b")):
        fig.text(0.0, ax.get_position().y1 + 0.03, f"({tag})", fontsize=10,
                 fontweight="bold", ha="left", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    print("wrote", stem + ".pdf/.png")


if __name__ == "__main__":
    main()
