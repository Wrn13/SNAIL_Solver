"""Publication figure: dressed leakage and transfer vs pump frequency (uncalibrated pulse).

Reads a leak-sweep directory's s*.jsonl (via plot_leak_sweep.load) and plots, per peak
|eta|, the dressed leakage (top) and the |100> -> |010> transfer (bottom). Dotted vertical
lines mark the bare SNAIL multiphoton resonances k w_p = w_s for k = 2..K_MAX (k = 1 lies
above the band); dash-dot lines the qubit-A ones k w_p = w_a for k in K_A (labelled along
the bottom, since 3 w_p = w_a sits 8 MHz from 4 w_p = w_s). No Floquet process labels, no peak markers.

Usage:  plot_leak_sweep_pub.py OUT [ETAS]   -> OUT/figs/leak_vs_wp_pub.pdf / .png
        ETAS: comma-separated |eta| to plot (default 1,1.4,1.8,2.2)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_leak_sweep import W_A, W_S, load  # noqa: E402

K_MAX = 8
K_A = (2, 3, 4, 5)       # qubit-A k w_p = w_a; k = 1 (3.5 GHz) is off the band
INK, INK2, GRID, RES, RES_A = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984", "#9b3fa8"
COLORS = ("#1d3a6e", "#2a78d6", "#1baf7a", "#eb6834")   # ordered by |eta|


def main():
    out = sys.argv[1]
    want = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,1.4,1.8,2.2").split(",")]
    data = load(out)
    etas = [e for e in sorted(data) if any(abs(e - w) < 1e-9 for w in want)]
    assert len(etas) == len(want), f"have {sorted(data)}, asked {want}"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "mathtext.fontset": "dejavusans", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True,
                           gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.08})
    xmax = max(float(data[e]["w_p_GHz"].max()) for e in etas)
    # draw high |eta| first so |eta| = 1 sits on top
    for e, c in reversed(list(zip(etas, COLORS))):
        d = data[e]
        z = 3 + (e == etas[0])
        ax[0].semilogy(d["w_p_GHz"], np.clip(d["leak"], 3e-7, 1), lw=0.7, color=c, zorder=z,
                       label=f"$|\\eta| = {e:g}$", solid_joinstyle="round")
        ax[1].plot(d["w_p_GHz"], d["transfer"], lw=0.7, color=c, zorder=z,
                   solid_joinstyle="round")
    for k in range(2, K_MAX + 1):
        x = W_S / k
        if x > xmax:
            continue
        for a in ax:
            a.axvline(x, color=RES, lw=0.7, ls=(0, (2, 2)), zorder=2)
        ax[0].text(x, 1.9, f"{k}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax[0].text(W_S / K_MAX - 0.03, 1.9, "$k$ =", ha="right", va="bottom", fontsize=7, color=INK2)
    for k in K_A:
        x = W_A / k
        for a in ax:
            a.axvline(x, color=RES_A, lw=0.7, ls=(0, (5, 1.5, 1, 1.5)), zorder=2)
        ax[0].text(x + 0.008, 4.5e-7, f"{k}", ha="left", va="bottom", fontsize=7, color=RES_A)
    ax[0].set_ylim(3e-7, 1.6)
    ax[0].set_yticks([10.0 ** p for p in range(-6, 1)])
    ax[0].set_ylabel("Dressed Leakage")
    ax[1].set_ylim(0, 1.03)
    ax[1].set_yticks([0, 0.5, 1])
    ax[1].set_ylabel("Transfer\n$|\\langle 010|U|100\\rangle|^2$")
    ax[1].set_xlabel(r"Pump Frequency $\omega_p/2\pi$ (GHz)")
    ax[1].set_xlim(0, xmax)
    for a in ax:
        a.xaxis.set_major_locator(MultipleLocator(0.25))
        a.xaxis.set_minor_locator(MultipleLocator(0.05))
        a.grid(True, which="major", color=GRID, lw=0.5, zorder=1)
        a.set_axisbelow(True)
        a.spines["right"].set_visible(False)
        a.spines["top"].set_visible(False)
    handles, labels = ax[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=RES, lw=0.7, ls=(0, (2, 2))))
    labels.append(r"$k\,\omega_p = \omega_s$")
    handles.append(plt.Line2D([], [], color=RES_A, lw=0.7, ls=(0, (5, 1.5, 1, 1.5))))
    labels.append(r"$k\,\omega_p = \omega_a$")
    order = list(range(len(etas)))[::-1] + [len(etas), len(etas) + 1]
    ax[0].legend([handles[i] for i in order], [labels[i] for i in order],
                 loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=len(order),
                 frameon=False, handlelength=1.8, fontsize=7.5)
    stem = os.path.join(out, "figs", "leak_vs_wp_pub")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    print("wrote", stem + ".pdf/.png")


if __name__ == "__main__":
    main()
