"""Floquet branches at one detuning: 3 vs 10 transmon levels, side by side.

The floquet_branches_d<delta> figures (plot_floquet_tracking.py) redrawn from the
12-coupler-level maps at both transmon truncations, three panels sharing one axis:

  (a) 3 transmon levels  (FLOQUET_DIR/levels12),        branches coloured by weight on
                                                          the process's leak state |f>
  (b) 10 transmon levels (FLOQUET_DIR/q10_levels12/...), the same
  (c) 10 transmon levels, coloured by weight on the watched transmon-|3> states
      (|300>, |030>, |301>, |031>) -- partners the 3-level map cannot hold

Quasienergies are relative to the process's computational branch (black), folded into
one zone. -90 MHz is added for the 4-pump A |1> -> |3> process (|100> -> |300>), which
needs >= 4 transmon levels.

Usage:  plot_floquet_branches_q10.py FLOQUET_DIR OUTDIR [DELTAS]
        DELTAS: comma list (default -240,-170,-90,-70,40,120,200)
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
from plot_floquet_tracking import (BRANCH_FIGS, ETA_PEAK, INK, INK2, WEIGHT_CMAP,  # noqa: E402
                                   clean, save, style)

PROCESSES = dict(M.PROCESSES)
PROCESSES["a13"] = ("doublet", "300", 4,
                    r"A $|1\rangle\to|3\rangle$: $|100\rangle\to|300\rangle$, 4 pumps")
FIGS = dict(BRANCH_FIGS)
FIGS[-90] = "a13"
HIGH = ("300", "030", "301", "031")
WINDOW = 320.0
ZOOM = {-90: (3.0, 0.4)}                # delta: (half window MHz, |eta| max)
SPIKE_NO = {-240: 1, -170: 2, -70: 3, 200: 4}      # markers on infidelity_vs_detuning


def panel(ax, tr, ini, W, wmax, window=WINDOW, eta_max=None, lw=1.0):
    """Branches relative to the computational one(s), coloured by W (n, dim)."""
    L, eta = tr["labels"], tr["eta"]
    E = tr["eps_GHz"] * 1e3
    zone = tr["w_p_GHz"] * 1e3
    if ini == "doublet":
        a, b = E[:, L.index("100")], E[:, L.index("010")]
        ref = 0.5 * (a + b - zone * np.round((b - a) / zone))
        comp = [L.index("100"), L.index("010")]
    else:
        ref = E[:, L.index(ini)]
        comp = [L.index(ini)]
    rel = (E - ref[:, None] + zone / 2) % zone - zone / 2
    segs, cols = [], []
    for m in range(rel.shape[1]):
        y = rel[:, m]
        if m in comp or np.all(np.abs(y) > window):
            continue
        pts = np.column_stack([eta, y])
        s = np.stack([pts[:-1], pts[1:]], axis=1)
        ok = np.abs(np.diff(y)) < zone / 4                           # no fold jumps
        segs.append(s[ok])
        cols.append(0.5 * (W[:-1, m] + W[1:, m])[ok])
    segs, cols = np.concatenate(segs), np.concatenate(cols)
    o = np.argsort(cols)                                              # heavy on top
    c = np.clip(cols[o] / wmax, 0, 1)
    lc = LineCollection(segs[o], cmap=WEIGHT_CMAP, norm=plt.Normalize(0, wmax),
                        linewidths=lw * (0.25 + 1.75 * c))
    lc.set_array(cols[o])
    ax.add_collection(lc)
    for m in comp:
        y = rel[:, m]
        y = np.where(np.abs(np.diff(y, prepend=y[0])) > zone / 4, np.nan, y)
        ax.plot(eta, y, color=INK, lw=1.2 * lw, zorder=5)
    ax.axvline(ETA_PEAK, color=INK2, lw=0.5, ls=":")
    ax.set_xlim(0, eta_max or eta[-1])
    ax.set_ylim(-window, window)
    clean(ax)
    return lc


def weight(tr, states):
    W = [np.asarray(tr["weights"][s]) for s in states if s in tr["weights"]]
    return sum(W) if W else None


def figure(fdir, delta, proc, outdir):
    p3 = M.path_for(fdir, 12, delta)
    p10 = M.path_for(os.path.join(fdir, "q10_levels12"), 12, delta)
    if not (os.path.exists(p3) and os.path.exists(p10)):
        print("missing map at", delta)
        return
    t3, t10 = M.load(p3), M.load(p10)
    ini, fin, _k, label = PROCESSES[proc]
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.3), sharey=True,
                           gridspec_kw={"wspace": 0.12})
    W3 = weight(t3, [fin])
    if W3 is None:                         # |300> does not exist at 3 levels
        W3 = np.zeros_like(t3["eps_GHz"])
        ax[0].text(0.5, 0.06, rf"no $|{fin}\rangle$ at 3 transmon levels",
                   transform=ax[0].transAxes, ha="center", fontsize=7, color=INK2)
    lc = panel(ax[0], t3, ini, W3, 0.5)
    panel(ax[1], t10, ini, weight(t10, [fin]), 0.5)
    lch = panel(ax[2], t10, ini, weight(t10, HIGH), 0.5)
    for a in ax:
        a.set_xticks([0, 0.5, 1.0, 1.5])
        a.set_xlabel(r"Constant pump $|\eta|$")
    if delta in ZOOM:                      # a narrow crossing: zoom on it
        win, emax = ZOOM[delta]
        ins = ax[1].inset_axes([0.42, 0.06, 0.55, 0.36])
        panel(ins, t10, ini, weight(t10, [fin]), 0.5, window=win, eta_max=emax, lw=0.8)
        ins.set_facecolor("white")
        ins.tick_params(labelsize=5.5, length=2)
        ins.set_title(rf"zoom: $\pm{win:g}$ MHz, $|\eta| \leq {emax:g}$", fontsize=6)
    ax[0].set_title("3 transmon levels")
    ax[1].set_title("10 transmon levels")
    ax[2].set_title(r"10 levels: weight on transmon $|3\rangle$ states")
    ax[0].set_ylabel(r"Quasienergy $-$ computational branch (MHz)")
    cb = fig.colorbar(lc, ax=ax[:2], pad=0.01, shrink=0.9, aspect=30)
    cb.set_label(rf"branch weight on $|{fin}\rangle$")
    cb.outline.set_visible(False)
    cb = fig.colorbar(lch, ax=ax[2], pad=0.02, shrink=0.9, aspect=30)
    cb.set_label(r"on $|300\rangle,|030\rangle,|301\rangle,|031\rangle$")
    cb.outline.set_visible(False)
    no = f"marker {SPIKE_NO[delta]}:  " if delta in SPIKE_NO else ""
    ini_lab = r"$|100\rangle,|010\rangle$" if ini == "doublet" else rf"$|{ini}\rangle$"
    fig.suptitle(rf"{no}$\omega_p/2\pi = {t10['w_p_GHz']:.3f}$ GHz ($\delta = {delta:+.0f}$ MHz), "
                 rf"{label};  black: {ini_lab}", fontsize=8.5, y=1.02)
    save(fig, os.path.join(outdir, f"floquet_branches_q3_vs_q10_d{delta:+.0f}"))


def main():
    fdir, outdir = sys.argv[1], sys.argv[2]
    ds = ([float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3
          else sorted(FIGS))
    os.makedirs(outdir, exist_ok=True)
    style()
    for d in ds:
        proc = FIGS.get(int(d), "a13")
        figure(fdir, d, proc, outdir)


if __name__ == "__main__":
    main()
