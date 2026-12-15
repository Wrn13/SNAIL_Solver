"""The infidelity-vs-detuning curve with the Floquet branches of its four marked spikes.

Top: `plot_wide_curve.py`'s figure (markers 1-4 at w_p = 1.510, 1.580, 1.680, 1.950 GHz).
Below, in the style of the floquet_branches_d<delta> figures: per marker, the Floquet
quasienergies vs constant pump |eta|, relative to the computational branch(es) of the
marker's leak process (black), every other branch coloured (and thickened) by its
population on the bare computational state(s), |100> + |010> (|000> for marker 1): the
branches that take computational character, whichever states they are made of (the
pumped coupler spreads a leak state over many coupler photon numbers, so weight on one
bare leak state such as |201> catches only part of it; weight on the leak manifold
colours every leak-manifold branch fully and shows nothing). Only the stretches of branch carrying at least W_SHOW are drawn. Maps from
floquet_groups_map.py (FLOQUET_DIR/groups/q<Q>_levels12).

Usage:  plot_spikes_floquet.py SCAN_DIR FLOQUET_DIR OUT_STEM [MAP_SUBDIR]
        MAP_SUBDIR default groups/q3_levels12 (3 transmon levels); groups/q10_levels12
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import floquet_branch_map as M  # noqa: E402
import plot_wide_curve as W  # noqa: E402
from plot_floquet_branches_q10 import FIGS, PROCESSES  # noqa: E402
from plot_floquet_tracking import WEIGHT_CMAP  # noqa: E402

ETA_PEAK = 1.3
W_SHOW = 0.1              # only branch stretches carrying at least this much leak weight
MAP_DIR = "groups/q3_levels12"   # 3 transmon levels; "groups/q10_levels12" for 10
WIDTH_IN = 7.0            # two-column journal width (178 mm); fonts are true size
W_MAX = 0.5               # colour / width saturate here
WINDOW = {1: 250.0, 2: 250.0, 3: 150.0, 4: 300.0}       # MHz, per marker
# Marker 4 (delta +200): the pump heats the coupler from |eta| ~ 1.0-1.1 in every
# truncation (3x3x12, 10x10x12, 10x10x24); the coupler truncation only sets how far it
# climbs (12 levels: |201>/|021>/|013>, as in the 3-level gate replay; 24 levels: n_s
# 6-11 and transmon >= +2).  Draw it from the 10x10x24 map with that label.
OVERRIDE = {4: ("groups/q10_levels24", 24, "Pump-induced coupler heating")}


def load(path):
    z = np.load(path)
    keys = [str(k) for k in z["watch"]]
    return {"eta": z["eta"], "labels": [str(x) for x in z["labels"]], "eps_GHz": z["eps_GHz"],
            "w_p_GHz": float(z["w_p_GHz"]), "qubit_levels": int(z["qubit_levels"]),
            "weights": {k: z["weights"][i] for i, k in enumerate(keys)}}


def comp_weight(tr, ini):
    """(n_eta, dim) every branch's population on the bare computational state(s)."""
    if ini == "doublet":
        return np.asarray(tr["weights"]["100"]) + np.asarray(tr["weights"]["010"])
    return np.asarray(tr["weights"][ini])


def relative(tr, ini):
    """(quasienergies relative to the computational branch(es), their columns, zone)."""
    L = tr["labels"]
    E = tr["eps_GHz"] * 1e3
    z = tr["w_p_GHz"] * 1e3
    if ini == "doublet":
        a, b = E[:, L.index("100")], E[:, L.index("010")]
        ref = 0.5 * (a + b - z * np.round((b - a) / z))
        comp = [L.index("100"), L.index("010")]
    else:
        ref = E[:, L.index(ini)]
        comp = [L.index(ini)]
    return (E - ref[:, None] + z / 2) % z - z / 2, comp, z


def branches(ax, tr, ini, Wt, win):
    eta = tr["eta"]
    rel, comp, z = relative(tr, ini)
    segs, cols = [], []
    for m in range(rel.shape[1]):
        y = rel[:, m]
        if m in comp or Wt[:, m].max() < W_SHOW or np.all(np.abs(y) > win):
            continue
        pts = np.column_stack([eta, y])
        s = np.stack([pts[:-1], pts[1:]], axis=1)
        w = 0.5 * (Wt[:-1, m] + Wt[1:, m])
        ok = (np.abs(np.diff(y)) < z / 4) & (w >= W_SHOW)           # no fold jumps
        segs.append(s[ok])
        cols.append(w[ok])
    lc = None
    if segs:
        segs, cols = np.concatenate(segs), np.concatenate(cols)
        o = np.argsort(cols)                                          # heavy on top
        lc = LineCollection(segs[o], cmap=WEIGHT_CMAP, norm=plt.Normalize(W_SHOW, W_MAX),
                            linewidths=0.6 + 1.7 * np.clip((cols[o] - W_SHOW) / (W_MAX - W_SHOW), 0, 1),
                            zorder=3)
        lc.set_array(cols[o])
        ax.add_collection(lc)
    for m in comp:
        y = rel[:, m]
        y = np.where(np.abs(np.diff(y, prepend=y[0])) > z / 4, np.nan, y)
        ax.plot(eta, y, color=W.INK, lw=1.4, zorder=5)
    ax.axvline(ETA_PEAK, color=W.INK2, lw=0.6, ls=":")
    ax.set_xlim(0, eta[-1])
    ax.set_ylim(-win, win)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.grid(True, color=W.GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return lc


def main():
    scan, fdir, stem = sys.argv[1:4]
    sub = sys.argv[4] if len(sys.argv) > 4 else MAP_DIR
    d, ys, f_p0, eta = W.series(scan)
    W.style()
    fig = plt.figure(figsize=(WIDTH_IN, 0.80 * WIDTH_IN))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.52)
    gs = outer[1].subgridspec(1, 4, wspace=0.45)
    top = fig.add_subplot(outer[0])
    W.draw(top, d, ys, f_p0, [k for k, _, _ in W.SERIES], legend=False, best_note=False)
    top.legend(loc="lower right", ncol=3, frameon=False, fontsize=7, handlelength=1.6)
    lc, axes = None, []
    for n, (f, mcol) in enumerate(W.SPIKES, 1):
        delta = int(round((f - f_p0) * 1e3))
        ini, fin, _k, label = PROCESSES[FIGS[delta]]
        msub, levels, label = OVERRIDE.get(n, (sub, 12, label))
        tr = load(M.path_for(os.path.join(fdir, msub), levels, delta))
        ax = fig.add_subplot(gs[0, n - 1])
        axes.append(ax)
        lc = branches(ax, tr, ini, comp_weight(tr, ini), WINDOW[n]) or lc
        ax.set_xlabel(r"Constant pump $|\eta|$")
        ax.text(-0.02, 1.16, str(n), transform=ax.transAxes, color="white", fontsize=6.5,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc=mcol, ec="none"))
        ax.set_title(rf"$\omega_p/2\pi = {f:.3f}$ GHz" + "\n" + label, fontsize=6)
        if n in OVERRIDE:
            ax.text(0.03, 0.03, rf"{tr['qubit_levels']}$\times${tr['qubit_levels']}$\times${levels} levels",
                    transform=ax.transAxes, fontsize=5.5, color=W.INK2, va="bottom")
        ax.tick_params(labelsize=6.5)
        ax.xaxis.label.set_size(7)
        if n == 1:
            ax.set_ylabel("Quasienergy relative to\ncomputational branch (MHz)", fontsize=7)
    cb = fig.colorbar(lc, ax=axes, pad=0.02, fraction=0.03, aspect=22)
    cb.ax.tick_params(labelsize=6.5)
    # panel labels for the paper, at the figure's left edge
    for ax, tag in ((top, "a"), (axes[0], "b")):
        fig.text(0.0, ax.get_position().y1 + 0.03, f"({tag})", fontsize=10,
                 fontweight="bold", ha="left", va="bottom")
    cb.set_label("Branch weight on computational state", fontsize=7)
    cb.outline.set_visible(False)
    print(f"caption: markers 1-3 {sub}, 12 coupler levels; marker 4 {OVERRIDE[4][0]}; quasienergy relative "
          "to the computational branch(es) (black); other branches coloured by their weight on "
          "the bare computational state(s) |100>+|010> (|000> for marker 1) (drawn where it "
          f"is at least {W_SHOW:g}); dotted: peak drive |eta|_peak = {eta:g}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    print("wrote", stem + ".pdf/.png")


if __name__ == "__main__":
    main()
