"""Leakage by input channel (leak_sweep "leak_in": population leaving the dressed
computational block, per input |AB> = |00>, |10>, |01>, |11>; the total "leak" is their mean),
Kerr-free (results/leak_sweeps/kerrfree_eta_2026-11-05) and g4 = 0 (24-level sweeps), |eta| = 1..2.6.

Writes DIR/figs/channels_<model>.png (full range) and channels_<model>_bands.png (zoom).

Usage:  plot_leak_channels.py [DIR]   (default results/leak_sweeps/kerrfree_eta_2026-11-05)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_kerrfree_eta as C  # noqa: E402

CH = [("|00⟩", "#2a78d6"), ("|10⟩", "#1baf7a"), ("|01⟩", "#eb6834"), ("|11⟩", "#6250d6")]
FLOOR = 1e-9
BANDS = [(0.40, 0.50), (0.85, 1.06), (1.19, 1.34), (1.50, 1.75), (1.80, 1.95)]
TITLE = {"KF": "Kerr-free Taylor, g4 = 3.54 MHz", "g4=0": "Taylor, g4 = 0"}


def channels(d, eta):
    pts = sorted((k[0], v["leak_in"]) for k, v in d.items() if abs(k[1] - eta) < 1e-9)
    w = np.array([p[0] for p in pts])
    return w, np.array([p[1] for p in pts])        # (N,), (N, 4)


def style(ax):
    ax.set_ylim(FLOOR, 1.5)
    ax.grid(True, color="0.9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def full(d, model, path):
    fig, axes = plt.subplots(len(C.ETAS), 1, figsize=(15, 13), sharex=True, sharey=True)
    for ax, eta in zip(axes, C.ETAS):
        w, li = channels(d, eta)
        for j, (lab, col) in enumerate(CH):
            ax.semilogy(w, np.maximum(li[:, j], FLOOR), color=col, lw=0.6, alpha=0.85,
                        label=lab if eta == C.ETAS[0] else None)
        ax.semilogy(w, np.maximum(li.mean(1), FLOOR), color="0.15", lw=0.6, ls=(0, (2, 2)),
                    label="total (mean)" if eta == C.ETAS[0] else None)
        ax.set_ylabel(f"|η| = {eta:g}\nleakage", fontsize=10)
        style(ax)
    axes[-1].set_xlim(0, 2.5)
    axes[-1].set_xlabel("ω_p (GHz)")
    fig.legend(loc="upper center", ncol=5, frameon=False, fontsize=10, title="input state |AB⟩")
    fig.suptitle(f"Leakage by input channel: {TITLE[model]} (uncalibrated, 24 levels)",
                 fontsize=11, y=0.94)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def bands(d, model, path):
    fig, axes = plt.subplots(len(C.ETAS), len(BANDS), figsize=(16, 13), sharey=True,
                             gridspec_kw=dict(width_ratios=[hi - lo for lo, hi in BANDS]))
    for r, eta in enumerate(C.ETAS):
        w, li = channels(d, eta)
        for c, (lo, hi) in enumerate(BANDS):
            ax = axes[r, c]
            m = (w >= lo - 1e-9) & (w <= hi + 1e-9)
            for j, (lab, col) in enumerate(CH):
                ax.semilogy(w[m], np.maximum(li[m, j], FLOOR), color=col, lw=1.1,
                            label=lab if (r, c) == (0, 0) else None)
            ax.set_xlim(lo, hi)
            style(ax)
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_title(f"{lo:.2f}–{hi:.2f} GHz", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"|η| = {eta:g}", fontsize=10)
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=10, title="input state |AB⟩")
    fig.suptitle(f"{TITLE[model]}", fontsize=11, y=0.94)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summary(d, model):
    print(f"\n{TITLE[model]}: median leak_in per channel [00, 10, 01, 11]; "
          f"share of total leakage carried by |11>")
    for eta in C.ETAS:
        _, li = channels(d, eta)
        med = np.median(li, 0)
        share = np.median(li[:, 3] / np.maximum(li.sum(1), 1e-15))
        dom = np.bincount(np.argmax(li, 1), minlength=4) / len(li)
        print(f"  |eta|={eta:<4g} " + "  ".join(f"{m:.1e}" for m in med)
              + f"   |11> share {share:.0%}   dominant channel 00/10/01/11 = "
              + "/".join(f"{x:.0%}" for x in dom))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/leak_sweeps/kerrfree_eta_2026-11-05"
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    data = {"KF": C.load([os.path.join(out, "s*of4.jsonl")]), "g4=0": C.load(C.G40)}
    for model, d in data.items():
        tag = "kerrfree" if model == "KF" else "g4_0"
        full(d, model, os.path.join(figs, f"channels_{tag}.png"))
        bands(d, model, os.path.join(figs, f"channels_{tag}_bands.png"))
        summary(d, model)
    print(figs)


if __name__ == "__main__":
    main()
