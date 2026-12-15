"""Infidelity-vs-detuning curve with the population of each marker's Floquet branch,
grouped by transmon state and coupler photon number, for markers 1-4.

Same top panel and markers as plot_spikes_floquet.py. Below, per marker, the full mode
vector of the Floquet branch labelled by the pane's initial state (|000> for marker 1,
|100> for 2-4; the state the title's process starts from), split relative to that
state's transmon pair (a0, b0) and k = q_a + q_b - (a0 + b0):
  qubit states (k = 0: |10>,|01> for |100>, |00> for |000>; the gate mixes |100> and
  |010>) with n_s = 0 / 1 / >= 2 coupler photons; +1 transmon excitation; >= +2;
  one fewer (k <= -1).  Transmon bands sum over n_s.
Shown as stacked areas: the bands add to 1.  Titles name the band(s) the process fills.

Needs maps with ``columns`` (floquet_groups_map.py).

Usage:  plot_spikes_floquet_groups.py SCAN_DIR FLOQUET_DIR OUT_STEM MAP_SUBDIR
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
from plot_spikes_floquet import ETA_PEAK, OVERRIDE, WIDTH_IN  # noqa: E402

LEVELS = 12
# Bands are relative to the pane's initial bare state |a0 b0 0> (the state its title
# starts from), excitation count k = a + b - (a0 + b0); "any n_s" sums coupler photons.
GROUPS = (   # (legend entry, colour); bare-state lists are in the docstring / caption
    ("Qubit states", "#3d3d3d"),
    ("+1 coupler photon", "#9a9a9a"),
    (r"+$\geq$2 coupler photons", "#4a90c8"),
    ("+1 transmon excitation", "#e8743b"),
    (r"+$\geq$2 transmon excitations", "#9e2a2b"),
    (r"$-$1 transmon excitation", "#8a6fc4"),
)
# Per marker: (initial state, title).  Marker 1's process fills the coupler-photon bands
# (grey, blue), 2 and 3 the +1 transmon band (orange), 4 the >= +2 band (red).
PANES = {
    1: ("000", r"$|000\rangle\to|00n\rangle$, $3\omega_p\to\omega_s$"),
    2: ("100", r"$|100\rangle\to|20n\rangle$, 5 pumps"),
    3: ("100", r"$|100\rangle\to|200\rangle$, 2 pumps"),
    4: ("100", r"Coupler heating $\to$ high levels"),
}


def load(fdir, sub, delta, levels=LEVELS):
    z = np.load(M.path_for(os.path.join(fdir, sub), levels, delta))
    Q = int(z["qubit_levels"])
    return z, Q


def grouped(z, Q, start):
    """(n_eta, 6) populations of the branch labelled `start` in GROUPS."""
    keys = [str(k) for k in z["column_keys"]]
    v = z["columns"][keys.index(start)]                 # (n_eta, dim)
    L = int(z["levels"])
    a0, b0 = int(start[0]), int(start[1])
    idx = np.arange(v.shape[1])
    a, r = np.divmod(idx, Q * L)
    b, n = np.divmod(r, L)
    k = a + b - (a0 + b0)
    masks = [(k == 0) & (n == 0), (k == 0) & (n == 1), (k == 0) & (n >= 2),
             k == 1, k >= 2, k <= -1]
    return np.stack([v[:, m].sum(axis=1) for m in masks], axis=1)


def main():
    scan, fdir, stem, sub = sys.argv[1:5]
    d, ys, f_p0, _eta = W.series(scan)
    W.style()
    fig = plt.figure(figsize=(WIDTH_IN, 0.76 * WIDTH_IN))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.8], hspace=0.55)
    gs = outer[1].subgridspec(1, 4, wspace=0.16)
    top = fig.add_subplot(outer[0])
    W.draw(top, d, ys, f_p0, [k for k, _, _ in W.SERIES], legend=False, best_note=False)
    top.legend(loc="lower right", ncol=3, frameon=False, fontsize=7, handlelength=1.6)
    axes, Q = [], None
    for i, (fp, mcol) in enumerate(W.SPIKES, 1):
        delta = int(round((fp - f_p0) * 1e3))
        start, label = PANES[i]
        msub, levels, _ = OVERRIDE.get(i, (sub, LEVELS, None))
        z, Q = load(fdir, msub, delta, levels)
        P = grouped(z, Q, start)
        x = z["eta"]
        ax = fig.add_subplot(gs[0, i - 1])
        axes.append(ax)
        polys = ax.stackplot(x, P.T, colors=[c for _, c in GROUPS], lw=0)
        for p, (name, _c) in zip(polys, GROUPS):
            p.set_label(name)
        ax.axvline(ETA_PEAK, color="white", lw=0.8, ls=":")
        ax.set_xlim(0, x[-1])
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1.0, 1.5], ["0", "0.5", "1", "1.5"])
        ax.set_xlabel(r"Constant pump $|\eta|$", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if i > 1:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Population of the\nFloquet branch", fontsize=7)
        ax.text(-0.02, 1.16, str(i), transform=ax.transAxes, color="white", fontsize=6.5,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc=mcol, ec="none"))
        ax.set_title(rf"$\omega_p/2\pi = {fp:.3f}$ GHz" + "\n" + label, fontsize=6)
        if i in OVERRIDE:
            ax.text(0.04, 0.04, rf"{Q}$\times${Q}$\times${levels} levels", transform=ax.transAxes,
                    fontsize=5.5, color="white", va="bottom")
        at = np.interp(ETA_PEAK, x, P[:, 0]), *[np.interp(ETA_PEAK, x, P[:, j]) for j in range(1, len(GROUPS))]
        print(f"marker {i} (delta {delta:+d}) at |eta| {ETA_PEAK}: "
              + ", ".join(f"{g[0]} {p:.2f}" for g, p in zip(GROUPS, at)))
    h, lab = axes[-1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.07), handlelength=1.2, columnspacing=1.5)
    for ax, tag in ((top, "a"), (axes[0], "b")):
        fig.text(0.0, ax.get_position().y1 + 0.03, f"({tag})", fontsize=10,
                 fontweight="bold", ha="left", va="bottom")
    print(f"caption: markers 1-3 {sub}, {LEVELS} coupler levels; marker 4 {OVERRIDE[4][0]} "
          "(not converged after |eta| ~ 1.05). Floquet branch of |000> (pane 1) / |100> (2-4) at "
          "constant |eta|, drive phase 0. Bands, |q_A q_B n> with n coupler photons: qubit states "
          "|100>,|010> [pane 1: |000>]; +1 photon |101>,|011> [|001>]; +>=2 photons [|00n>]; "
          "+1 excitation |20n>,|11n>,|02n> [|10n>,|01n>]; +>=2 excitations; -1 excitation |00n> (panes 2-4; empty in pane 1). All bands are relative to the start state")
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    print("wrote", stem + ".pdf/.png")


if __name__ == "__main__":
    main()
