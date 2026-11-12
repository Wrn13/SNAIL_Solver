"""16 vs 24 (vs 32) coupler levels on the truncation-flagged points of the g4 scan
(scripts/kf_g4_levels_gpu.sh). Writes OUT/levels_check/summary.txt and figs/levels.png.

Per point: |d leak|, |d transfer|, |d F_avg| between cutoffs, and top_max at each. Per g4:
counts of points whose leakage moves by > 1e-3 / > 1e-2, and whether the band medians of the
16-level scan (summary.txt bands) move once those points are replaced by their 24-level values.

Usage:  compare_kf_g4_levels.py OUT
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BANDS = [(1.50, 1.55), (1.63, 1.69), (1.76, 1.80), (1.80, 1.88), (1.88, 1.96), (1.96, 2.00)]


def rows(pattern):
    d = {}
    for f in glob.glob(pattern):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                d[round(r["w_p_GHz"], 6)] = r
    return d


def g4v(name):
    return float(name.split("_")[1].replace("p", "."))


def main():
    out = sys.argv[1]
    C = os.path.join(out, "levels_check")
    os.makedirs(os.path.join(C, "figs"), exist_ok=True)
    S = ["Coupler truncation check: points with 16-level top_max > threshold re-run at 24 "
         "(and 32 for g4 < 1 MHz) levels\n"]
    S.append(f"{'g4':>5}{'n':>6}{'med|dL| 16-24':>15}{'max|dL|':>10}{'#>1e-3':>8}{'#>1e-2':>8}"
             f"{'med top24':>11}{'n32':>6}{'med|dL| 24-32':>15}{'max':>9}")
    allpts = []
    band_shift = []
    for d in sorted(glob.glob(os.path.join(out, "g4_*")), key=lambda p: g4v(os.path.basename(p))):
        g = os.path.basename(d)
        r16 = rows(os.path.join(d, "s*of*.jsonl"))
        r16.update(rows(os.path.join(out, "lowwp", g, "s*of*.jsonl")))
        r24 = rows(os.path.join(C, "L24", g, "s*of*.jsonl"))
        r32 = rows(os.path.join(C, "L32", g, "s*of*.jsonl"))
        if not r24:
            continue
        w = sorted(set(r24) & set(r16))
        dL = np.array([abs(r24[x]["leak"] - r16[x]["leak"]) for x in w])
        t24 = np.array([r24[x]["top_max"] for x in w])
        w3 = sorted(set(r32) & set(r24))
        d3 = np.array([abs(r32[x]["leak"] - r24[x]["leak"]) for x in w3])
        S.append(f"{g4v(g):>5.2f}{len(w):>6d}{np.median(dL):>15.1e}{dL.max():>10.1e}"
                 f"{int((dL > 1e-3).sum()):>8d}{int((dL > 1e-2).sum()):>8d}{np.median(t24):>11.1e}"
                 + (f"{len(w3):>6d}{np.median(d3):>15.1e}{d3.max():>9.1e}" if w3 else ""))
        for x in w:
            allpts.append((g4v(g), x, r16[x]["leak"], r24[x]["leak"],
                           r32[x]["leak"] if x in r32 else np.nan, r16[x]["top_max"], r24[x]["top_max"]))
        # band medians, 16 levels as scanned vs with flagged points replaced by 24 levels
        for lo, hi in BANDS:
            ws = [x for x in r16 if lo - 1e-9 <= x <= hi + 1e-9]
            if not ws:
                continue
            a = np.median([r16[x]["leak"] for x in ws])
            b = np.median([(r24.get(x) or r16[x])["leak"] for x in ws])
            band_shift.append((g4v(g), lo, hi, a, b))
    S.append("\nBand median leakage, 16 levels vs flagged points replaced by 24 levels "
             "(largest relative changes):")
    band_shift.sort(key=lambda r: -abs(np.log(max(r[4], 1e-12) / max(r[3], 1e-12))))
    for g, lo, hi, a, b in band_shift[:20]:
        S.append(f"  g4 {g:.2f}  {lo:.2f}-{hi:.2f}: {a:.2e} -> {b:.2e}")
    open(os.path.join(C, "summary.txt"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))
    if allpts:
        A = np.array(allpts)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sc = axes[0].scatter(A[:, 2], A[:, 3], c=A[:, 0], s=4, cmap="coolwarm")
        axes[0].plot([1e-6, 1], [1e-6, 1], "k--", lw=0.7)
        axes[0].set(xscale="log", yscale="log", xlabel="leakage, 16 levels",
                    ylabel="leakage, 24 levels", title="flagged points")
        fig.colorbar(sc, ax=axes[0], label="g4 (MHz)")
        axes[1].scatter(A[:, 5], np.abs(A[:, 3] - A[:, 2]) + 1e-9, c=A[:, 0], s=4, cmap="coolwarm")
        axes[1].set(xscale="log", yscale="log", xlabel="top_max at 16 levels",
                    ylabel="|leak(24) - leak(16)|")
        for ax in axes:
            ax.grid(True, color="0.9", lw=0.6)
        fig.tight_layout()
        fig.savefig(os.path.join(C, "figs", "levels.png"), dpi=140)


if __name__ == "__main__":
    main()
