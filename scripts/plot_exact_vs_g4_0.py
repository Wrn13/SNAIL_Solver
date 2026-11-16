"""Uncalibrated dressed leakage vs w_p, band by band: the old g4 = 0 Taylor coupler, the
Kerr-free Taylor coupler (g4 = 3.54 MHz) and the exact SNAIL potential (alpha = 0.15,
0.20), at |eta| = 1 and 1.3, 24 coupler levels. Same data as compare_exact_models.py
(comparison.txt), as a figure.

Usage:  plot_exact_vs_g4_0.py [OUT.png]
        (default results/models/exact_snail_2026-11-04/figs/exact_vs_g4_0.png)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_exact_models as C  # noqa: E402

BANDS = [(0.40, 0.50), (1.19, 1.34), (1.50, 1.75), (1.80, 1.95)]
ETAS = (1.0, 1.3)
STYLE = {   # fixed categorical order; dashes as a second, non-colour cue
    "g4=0":         dict(color="#2a78d6", ls="-", label="Taylor, g4 = 0"),
    "KF-Taylor":    dict(color="#eb6834", ls="-", label="Taylor, Kerr-free g4 = 3.54 MHz"),
    "exact a=0.15": dict(color="#1baf7a", ls="--", label="exact SNAIL, α = 0.15"),
    "exact a=0.20": dict(color="#6250d6", ls=":", label="exact SNAIL, α = 0.20"),
}
FLOOR = 1e-9


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else \
        "results/models/exact_snail_2026-11-04/figs/exact_vs_g4_0.png"
    data = {k: C.load(v) for k, v in C.RUNS.items()}
    fig, axes = plt.subplots(len(ETAS), len(BANDS), figsize=(15, 6.6), sharey=True,
                             gridspec_kw=dict(width_ratios=[hi - lo for lo, hi in BANDS]))
    for r, eta in enumerate(ETAS):
        for c, (lo, hi) in enumerate(BANDS):
            ax = axes[r, c]
            for name, d in data.items():
                pts = sorted((k[0], v["leak"]) for k, v in d.items()
                             if abs(k[1] - eta) < 1e-9 and lo - 1e-9 <= k[0] <= hi + 1e-9)
                if not pts:
                    continue
                w, le = np.array(pts).T
                s = STYLE[name]
                ax.semilogy(w, np.maximum(le, FLOOR), color=s["color"], ls=s["ls"],
                            lw=1.4 if name == "g4=0" else 1.8,
                            label=s["label"] if (r, c) == (0, 0) else None)
            ax.set_xlim(lo, hi)
            ax.set_ylim(FLOOR, 1.5)
            ax.grid(True, which="major", color="0.88", lw=0.6)
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(f"{lo:.2f}–{hi:.2f} GHz", fontsize=10)
            if r == len(ETAS) - 1:
                ax.set_xlabel("ω_p (GHz)", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"|η| = {eta:g}\nleakage", fontsize=10)
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Uncalibrated leakage: g4 = 0 vs Kerr-free vs exact SNAIL "
                 "(24 coupler levels; floored at 1e-9)", fontsize=11, y=0.955)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
