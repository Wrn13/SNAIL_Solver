"""Publication figure: gate infidelity vs pump detuning for the 1 MHz-wide eta = 1.3 scan.

Coherent 1 - F of the bare pulse, the ridge chirp, and chirp + the fixed DRAG set, per
detuning delta = (w_p - w_a/2)/2pi (the series of figs_fine/table.txt), with the
absolute pump frequency on the top axis. All pulses are calibrated at one
peak drive |eta|_peak (target_eta); it is printed for the caption, not drawn. Columns where no chirp could be measured leave
a gap in the Chirp series (chirp == bare there is a calibration artefact, not a
measurement), as do pass C's failed columns.

Usage:  plot_wide_curve.py SCAN_DIR OUT_STEM [SERIES]   -> OUT_STEM.pdf / OUT_STEM.png
        SERIES: comma-separated subset of bare,chirp,drag (default all three); the
        "best" marker goes on the last one listed
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = (("bare", "Bare", "#2a78d6"),
          ("chirp", "Chirp", "#eb6834"),
          ("drag", "Chirp + DRAG", "#1baf7a"))
# pump-frequency spikes (GHz) marked with a coloured vertical line, labelled on top
SPIKES = ((1.510, "#8a3ffc"), (1.580, "#d12771"), (1.680, "#b28600"), (1.950, "#6f4e37"))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def series(scan):
    A = {round(x["delta_GHz"] * 1e3): x for x in
         json.load(open(os.path.join(scan, "curves_nodrag_fine_flagged.json")))}
    C = {round(x["delta_GHz"] * 1e3): x for x in
         json.load(open(os.path.join(scan, "curves_subharmleak_fine_flagged.json")))}
    d = np.array(sorted(A))

    def get(D, name, mask=None):
        v = []
        for k in d:
            t = ((D[k].get("traces") or {}).get(name) or {})
            ok = t and (mask is None or not D[k].get(mask))
            v.append(t.get("infidelity_coherent", np.nan) if ok else np.nan)
        return np.array(v, float)

    f_p0 = float(np.median([A[k]["w_p_GHz"] - A[k]["delta_GHz"] for k in d]))   # w_a/4pi
    etas = {round(float(x["target_eta"]), 3) for x in (*A.values(), *C.values())}
    assert len(etas) == 1, f"expected one target eta, got {sorted(etas)}"
    return d, {"bare": get(A, "bare"), "chirp": get(A, "chirp+DRAG", "chirp_excluded"),
               "drag": get(C, "chirp+DRAG")}, f_p0, etas.pop()


def style():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "mathtext.fontset": "dejavusans", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "pdf.fonttype": 42})


def draw(ax, d, ys, f_p0, keys, legend=True, best_note=True):
    """The infidelity curves, pump-frequency top axis, spike markers and best point."""
    for key, label, col in SERIES:
        if key not in keys:
            continue
        ax.plot(d, ys[key], color=col, lw=1.0, label=label, zorder=2 + (key == "drag"),
                solid_joinstyle="round")
    ax.set_yscale("log")
    ax.set_xlim(-252, 252)
    ax.set_ylim(1.5e-3, 2.6)
    ax.set_xticks(np.arange(-250, 251, 50))
    ax.set_xlabel(r"Pump Detuning $\delta = (\omega_p - \omega_a/2)/2\pi$ (MHz)")
    ax.set_ylabel(r"Coherent Gate Infidelity $1-F$")
    ax.grid(True, which="major", color=GRID, lw=0.5, zorder=1)
    ax.set_axisbelow(True)
    ax.spines["right"].set_visible(False)

    # absolute pump frequency f_p = w_a/4pi + delta on the top axis
    top = ax.secondary_xaxis("top", functions=(lambda x: f_p0 + x * 1e-3,
                                               lambda f: (f - f_p0) * 1e3))
    top.set_xticks(np.arange(1.50, 2.001, 0.05))
    top.set_xlabel(r"Pump Frequency $\omega_p/2\pi$ (GHz)")
    top.tick_params(colors=INK2, width=0.6)

    # the four pump spikes analysed in docs/floquet-analysis.md, marked at their w_p
    # as solid lines with a numbered marker on top (the numbers are keyed in the caption)
    for n, (f, col) in enumerate(SPIKES, 1):
        x = (f - f_p0) * 1e3
        ax.axvline(x, color=col, lw=0.9, alpha=0.9, zorder=1.5)
        ax.text(x, 0.955, str(n), transform=ax.get_xaxis_transform(), color="white",
                fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="none"))
        print(f"caption: marker {n} = w_p/2pi {f:.3f} GHz (delta {x:+.0f} MHz)")

    if best_note:                                # the best point, annotated
        yb = ys[keys[-1]]
        best = int(np.nanargmin(yb))
        m, e = f"{yb[best]:.1e}".split("e")
        ax.annotate(f"Best: ${m}\\times10^{{{int(e)}}}$\nat {d[best]:+.0f} MHz".replace("-", "−"),
                    (d[best], yb[best]), (d[best] - 14, 2.2e-3), fontsize=7, ha="right",
                    color=INK2, va="center", zorder=1.7,
                    bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    if legend:
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2),
                  ncol=len(handles), frameon=False, handlelength=1.8, fontsize=7.5)


def main():
    scan, stem = sys.argv[1], sys.argv[2]
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 else [k for k, _, _ in SERIES]
    d, ys, f_p0, eta = series(scan)
    style()
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    draw(ax, d, ys, f_p0, keys)
    # the peak drive |eta|_peak (held fixed across the scan) goes in the caption
    print(f"caption: peak drive |eta|_peak = {eta:g}")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    fig.savefig(stem + ".png", dpi=300, bbox_inches="tight")
    print("wrote", stem + ".pdf/.png")


if __name__ == "__main__":
    main()
