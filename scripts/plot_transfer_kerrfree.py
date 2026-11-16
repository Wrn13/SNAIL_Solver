"""Uncalibrated transfer |<010~|U|100~>|^2 vs w_p, Kerr-free vs g4 = 0 (24 levels), one
row per |eta|; plus a band zoom and, per |eta|, the density of Kerr-free points in
(transfer, leakage) with the good-gate corner counted.

Same pulses as compare_kerrfree_eta.py: sine_power m = 3, t_g = t_g0(|eta|) = 138.9 ns/|eta|,
area set for a full iSWAP at leading order, no amplitude/frequency calibration.

Writes DIR/figs/transfer.png, transfer_bands.png, leak_vs_transfer.png.

Usage:  plot_transfer_kerrfree.py [DIR]   (default results/leak_sweeps/kerrfree_eta_2026-11-05)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_kerrfree_eta as C  # noqa: E402

BANDS = [(0.40, 0.50), (0.85, 1.06), (1.19, 1.34), (1.50, 1.75), (1.80, 1.95)]


def spines(ax):
    ax.grid(True, color="0.9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/leak_sweeps/kerrfree_eta_2026-11-05"
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    data = {"g4=0": C.load(C.G40), "KF": C.load([os.path.join(out, "s*of4.jsonl")])}

    fig, axes = plt.subplots(len(C.ETAS), 1, figsize=(15, 12), sharex=True, sharey=True)
    for ax, eta in zip(axes, C.ETAS):
        for k in ("g4=0", "KF"):
            w, t = C.arr(data[k], eta, "transfer")
            ax.plot(w, t, color=C.COL[k], lw=0.7, label=C.LAB[k] if eta == C.ETAS[0] else None)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(f"|η| = {eta:g}\ntransfer", fontsize=10)
        spines(ax)
    axes[-1].set_xlim(0, 2.5)
    axes[-1].set_xlabel("ω_p (GHz)")
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Uncalibrated transfer |⟨010|U|100⟩|² (24 coupler levels)", fontsize=11, y=0.955)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(figs, "transfer.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(len(C.ETAS), len(BANDS), figsize=(16, 12), sharey=True,
                             gridspec_kw=dict(width_ratios=[hi - lo for lo, hi in BANDS]))
    for r, eta in enumerate(C.ETAS):
        for c, (lo, hi) in enumerate(BANDS):
            ax = axes[r, c]
            for k in ("g4=0", "KF"):
                w, t = C.arr(data[k], eta, "transfer")
                m = (w >= lo - 1e-9) & (w <= hi + 1e-9)
                ax.plot(w[m], t[m], color=C.COL[k], lw=1.2,
                        label=C.LAB[k] if (r, c) == (0, 0) else None)
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, 1.02)
            ax.tick_params(labelsize=8)
            spines(ax)
            if r == 0:
                ax.set_title(f"{lo:.2f}–{hi:.2f} GHz", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"|η| = {eta:g}", fontsize=10)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(figs, "transfer_bands.png"), dpi=140)
    plt.close(fig)

    # small multiples, one per |eta|: density of points in (transfer, log10 leakage),
    # the target corner (T >= 0.9, leak < 1e-4) outlined and counted
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    import matplotlib.patheffects as pe
    fig, axes = plt.subplots(1, len(C.ETAS), figsize=(17, 4.6), sharex=True, sharey=True)
    hb = None
    for ax, eta in zip(axes, C.ETAS):
        _, le = C.arr(data["KF"], eta)
        _, t = C.arr(data["KF"], eta, "transfer")
        y = np.log10(np.maximum(le, C.FLOOR))
        hb = ax.hexbin(t, y, gridsize=(22, 18), extent=(0, 1, -9, 0), cmap="Blues",
                       norm=LogNorm(vmin=1, vmax=300), mincnt=1, linewidths=0.2,
                       edgecolors="white")
        ax.add_patch(Rectangle((0.9, -9), 0.1, 5, fill=False, ec="#c0392b", lw=1.6,
                               zorder=5))
        n = int(np.sum((t >= 0.9) & (le < 1e-4)))
        ax.text(0.885, -3.9, f"{n} of {t.size}\nin box", ha="right", va="top", fontsize=9,
                color="0.15", zorder=6,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        ax.set_title(f"|η| = {eta:g}   (t_g = {138.89 / eta:.0f} ns)", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(-9, 0)
        ax.set_xlabel("transfer |⟨010|U|100⟩|²", fontsize=9)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xticks([0.25, 0.75], minor=True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(True, color="0.92", lw=0.6)
    axes[0].set_yticks(range(-9, 1))
    axes[0].set_yticklabels([("≤1e-9" if k == -9 else f"1e{k}") if k else "1"
                             for k in range(-9, 1)], fontsize=8)
    axes[0].set_ylabel("leakage")
    fig.subplots_adjust(left=0.05, right=0.92, bottom=0.14, top=0.85, wspace=0.14)
    cb = fig.colorbar(hb, cax=fig.add_axes([0.935, 0.14, 0.01, 0.71]))
    cb.set_label("ω_p points per cell (1 MHz grid)", fontsize=9)
    fig.suptitle("Kerr-free, uncalibrated: where the 2,491 pump frequencies land at each "
                 "drive strength.  Red box = good gate (transfer ≥ 0.9, leakage < 1e-4)",
                 fontsize=11, x=0.45, y=0.99)
    fig.savefig(os.path.join(figs, "leak_vs_transfer.png"), dpi=140)
    plt.close(fig)

    print("Kerr-free: points with transfer >= 0.9 and leak < 1e-4, per |eta|")
    for eta in C.ETAS:
        w, le = C.arr(data["KF"], eta)
        _, t = C.arr(data["KF"], eta, "transfer")
        _, t0 = C.arr(data["g4=0"], eta, "transfer")
        m = (t >= 0.9) & (le < 1e-4)
        segs = []
        for i in np.nonzero(m)[0]:
            if segs and w[i] - segs[-1][1] <= 0.0015:
                segs[-1][1] = w[i]
            else:
                segs.append([w[i], w[i]])
        print(f"  |eta|={eta:g}: median T KF {np.median(t):.2f}, g4=0 {np.median(t0):.2f}; "
              f"{m.sum()} pts  " + ", ".join(f"{a:.3f}-{b:.3f}" for a, b in segs if b - a >= 0.004))
    print(figs)


if __name__ == "__main__":
    main()
