"""Kerr-free Taylor (g4 = 3.54 MHz) vs g4 = 0 Taylor: uncalibrated leakage and transfer at
|eta| = 1, 1.3, 1.8, 2.2, 2.6, 24 coupler levels, w_p = 0.010..2.500 GHz at 1 MHz.

Writes DIR/comparison.txt and DIR/figs/{overlay,ratio,best}.png.

Usage:  compare_kerrfree_eta.py [DIR]   (default results/leak_sweeps/kerrfree_eta_2026-11-05)
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ETAS = (1.0, 1.3, 1.8, 2.2, 2.6)
G40 = ["results/leak_sweeps/leak_sweep_24lvl_2026-10-29/**/*.jsonl",
       "results/leak_sweeps/leak_sweep_eta1p3_24lvl_2026-11-02/s*of4.jsonl"]
BANDS = [(0.40, 0.50), (1.19, 1.34), (1.50, 1.75), (1.555, 1.592), (1.80, 1.95)]
FLOOR = 1e-9
COL = {"g4=0": "#2a78d6", "KF": "#eb6834"}
LAB = {"g4=0": "Taylor, g4 = 0", "KF": "Taylor, Kerr-free g4 = 3.54 MHz"}
ETA_COL = ["#2a78d6", "#1baf7a", "#eb6834", "#e34948", "#6250d6"]


def load(pats):
    d = {}
    for pat in pats:
        for f in glob.glob(pat, recursive=True):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r and r.get("levels") == 24:
                    d.setdefault((round(r["w_p_GHz"], 3), round(r["eta"], 2)), r)
    return d


def arr(d, eta, key="leak"):
    pts = sorted((k[0], v[key]) for k, v in d.items() if abs(k[1] - eta) < 1e-9)
    return np.array(pts).T if pts else (np.array([]), np.array([]))


def runmed(y, n=21):
    pad = np.pad(y, n // 2, mode="edge")
    return np.array([np.median(pad[i:i + n]) for i in range(len(y))])


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/leak_sweeps/kerrfree_eta_2026-11-05"
    data = {"g4=0": load(G40), "KF": load([os.path.join(out, "s*of4.jsonl")])}
    L = []
    L.append("Uncalibrated dressed leakage, 24 coupler levels. ratio = leak(KF) / leak(g4=0) "
             "per point (floored at 1e-9);")
    L.append("'KF better' = fraction of points where KF leakage is lower.\n")
    for eta in ETAS:
        w0, l0 = arr(data["g4=0"], eta)
        w1, l1 = arr(data["KF"], eta)
        _, t0 = arr(data["g4=0"], eta, "transfer")
        _, t1 = arr(data["KF"], eta, "transfer")
        assert np.allclose(w0, w1), eta
        rat = np.maximum(l1, FLOOR) / np.maximum(l0, FLOOR)
        L.append(f"|eta| = {eta:g}   ({len(w1)} points)")
        L.append(f"  {'band (GHz)':<14}{'min g4=0':>10}{'@':>7}{'min KF':>10}{'@':>7}"
                 f"{'med g4=0':>10}{'med KF':>10}{'med ratio':>10}{'KF better':>10}"
                 f"{'#<1e-4 g4=0':>12}{'#<1e-4 KF':>10}")
        for lo, hi in [(0.010, 2.500)] + BANDS:
            m = (w1 >= lo - 1e-9) & (w1 <= hi + 1e-9)
            i0, i1 = np.argmin(l0[m]), np.argmin(l1[m])
            L.append(f"  {lo:.3f}-{hi:.3f}{l0[m][i0]:>11.1e}{w0[m][i0]:>7.3f}"
                     f"{l1[m][i1]:>10.1e}{w1[m][i1]:>7.3f}"
                     f"{np.median(l0[m]):>10.1e}{np.median(l1[m]):>10.1e}"
                     f"{np.median(rat[m]):>10.1e}{np.mean(l1[m] < l0[m]):>10.0%}"
                     f"{np.sum(l0[m] < 1e-4):>12d}{np.sum(l1[m] < 1e-4):>10d}")
        # 10 lowest-leakage points per model, with transfer
        for k, (l, t) in (("g4=0", (l0, t0)), ("KF", (l1, t1))):
            o = np.argsort(l)[:8]
            L.append(f"  lowest {k:<5}: " + ", ".join(
                f"{w1[i]:.3f} ({l[i]:.0e}, T={t[i]:.2f})" for i in o))
        L.append("")
    txt = "\n".join(L)
    open(os.path.join(out, "comparison.txt"), "w").write(txt + "\n")
    print(txt)

    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    # 1. overlay: full range, one row per eta
    fig, axes = plt.subplots(len(ETAS), 1, figsize=(15, 13), sharex=True, sharey=True)
    for ax, eta in zip(axes, ETAS):
        for k in ("g4=0", "KF"):
            w, le = arr(data[k], eta)
            ax.semilogy(w, np.maximum(le, FLOOR), color=COL[k], lw=0.7,
                        alpha=0.9 if k == "KF" else 0.8, label=LAB[k] if eta == ETAS[0] else None)
        ax.set_ylim(FLOOR, 1.5)
        ax.set_ylabel(f"|η| = {eta:g}\nleakage", fontsize=10)
        ax.grid(True, color="0.9", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("ω_p (GHz)")
    axes[-1].set_xlim(0, 2.5)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Uncalibrated leakage, Kerr-free vs g4 = 0 (24 coupler levels, floored at 1e-9)",
                 fontsize=11, y=0.975)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(figs, "overlay.png"), dpi=140)
    plt.close(fig)

    # 2. ratio: 21 MHz running median of log10(KF / g4=0), all eta on one axis
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for eta, c in zip(ETAS, ETA_COL):
        w, l0 = arr(data["g4=0"], eta)
        _, l1 = arr(data["KF"], eta)
        r = np.log10(np.maximum(l1, FLOOR) / np.maximum(l0, FLOOR))
        ax.plot(w, runmed(r), color=c, lw=1.3, label=f"|η| = {eta:g}")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlim(0, 2.5)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("ω_p (GHz)")
    ax.set_ylabel("log10 leak(KF) / leak(g4=0)\n(21 MHz running median)")
    ax.text(0.01, 2.6, "Kerr-free worse ↑", fontsize=9, color="0.3")
    ax.text(0.01, -2.8, "Kerr-free better ↓", fontsize=9, color="0.3")
    ax.grid(True, color="0.9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=5, frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "ratio.png"), dpi=140)
    plt.close(fig)

    # 3. band zoom: rows eta, columns bands
    fig, axes = plt.subplots(len(ETAS), len(BANDS) - 1, figsize=(15, 13), sharey=True,
                             gridspec_kw=dict(width_ratios=[hi - lo for lo, hi in
                                                            BANDS if (lo, hi) != (1.555, 1.592)]))
    bz = [b for b in BANDS if b != (1.555, 1.592)]
    for r, eta in enumerate(ETAS):
        for c, (lo, hi) in enumerate(bz):
            ax = axes[r, c]
            for k in ("g4=0", "KF"):
                w, le = arr(data[k], eta)
                m = (w >= lo - 1e-9) & (w <= hi + 1e-9)
                ax.semilogy(w[m], np.maximum(le[m], FLOOR), color=COL[k], lw=1.2,
                            label=LAB[k] if (r, c) == (0, 0) else None)
            ax.set_xlim(lo, hi)
            ax.set_ylim(FLOOR, 1.5)
            ax.grid(True, color="0.9", lw=0.6)
            ax.tick_params(labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(f"{lo:.2f}–{hi:.2f} GHz", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"|η| = {eta:g}", fontsize=10)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(figs, "bands.png"), dpi=140)
    plt.close(fig)
    print(figs)


if __name__ == "__main__":
    main()
