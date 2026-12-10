"""Plots of the g5/g6 higher-order-mixing study (scripts/g56_study.sh,
scripts/leak_sweep_scq_gpu.py rows).

    plot_g56_study.py OUT [--tq results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12/g4_3p54]

OUT holds one folder per (g5, g6) point, g5_<MHz>_g6_<MHz>/; g5_0_g6_0 is the baseline.
Writes:
  figs/g56_strip.png/.pdf   against w_p, small multiples on one shared x axis:
                            leakage, peak coupler occupation, F_avg, t_g. Baseline in dark
                            grey, each (g5, g6) point in a fixed categorical slot (the order of
                            G56_POINTS), and the TQ model (fixed lambda) dashed grey where present
  figs/g56_delta.png/.pdf   log10(leak / leak_baseline) per point against w_p
  summary.md                per point: rows, median leak and F, and the median leak ratio and
                            F change against the baseline
The study is uncalibrated (nominal pump frequency, sin^3 at |eta|), so F mostly measures the
static Stark detuning; leakage and coupler heating are the model-sensitive quantities.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference categorical palette (dataviz skill, light mode), assigned in fixed order
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
         "#ec4647"]
BASE, TQ, INK, GRID = "#3d3d3d", "#9c9c9c", "#1f1f1f", "#e6e6e6"
FLOOR = 1e-7


def rows(d):
    out = {}
    for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                out[round(r["w_p_GHz"], 6)] = r
    return out


def point_of(name):
    m = re.fullmatch(r"g5_(m?[\dp]+)_g6_(m?[\dp]+)", name)
    if not m:
        return None
    f = lambda s: float(s.replace("m", "-").replace("p", "."))   # noqa: E731
    return f(m.group(1)), f(m.group(2))


def label(pt):
    return f"g5 {pt[0]:g}, g6 {pt[1]:g} MHz"


def series(r, key):
    w = np.array(sorted(r))
    return w, np.array([r[x][key] for x in w], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tq", default="results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12/g4_3p54")
    a = ap.parse_args()
    order = []
    order_file = os.path.join(a.out, "points.txt")       # launch order = colour order
    if os.path.exists(order_file):
        order = [tuple(float(v) for v in ln.split(":")) for ln in open(order_file).read().split()]
    data = {}
    for d in sorted(glob.glob(os.path.join(a.out, "g5_*_g6_*"))):
        pt = point_of(os.path.basename(d))
        r = rows(d)
        if pt is not None and r:
            data[pt] = r
    if (0.0, 0.0) not in data:
        raise SystemExit(f"no baseline rows (g5_0_g6_0) under {a.out}")
    others = [p for p in order if p in data and p != (0.0, 0.0)]
    others += sorted(p for p in data if p not in others and p != (0.0, 0.0))
    if len(others) > len(SLOTS):
        raise SystemExit(f"{len(others)} (g5, g6) points: more than {len(SLOTS)} colours; "
                         f"plot subsets (facet) instead of generating hues")
    colour = {p: SLOTS[k] for k, p in enumerate(others)}
    base = data[(0.0, 0.0)]
    allw = [w for r in data.values() for w in r]
    lo, hi = min(allw), max(allw)
    pad = 0.02 * max(hi - lo, 1e-3)
    tq = rows(a.tq) if a.tq and os.path.isdir(a.tq) else {}
    tq = {w: r for w, r in tq.items() if lo - pad <= w <= hi + pad}     # study range only
    figs = os.path.join(a.out, "figs")
    os.makedirs(figs, exist_ok=True)

    panels = [("leak", "leakage", True), ("n_c_max", "peak coupler ⟨n⟩", False),
              ("F_avg", "F_avg (uncalibrated)", False), ("t_g_ns", "t_g (ns)", False)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.0, 9.5), sharex=True)
    for ax, (key, name, logy) in zip(axes, panels):
        if tq and key != "t_g_ns":
            w, y = series(tq, key)
            ax.plot(w, np.maximum(y, FLOOR) if logy else y, color=TQ, lw=1.4, ls="--",
                    label="TQ model (fixed λ)")
        w, y = series(base, key)
        ax.plot(w, np.maximum(y, FLOOR) if logy else y, color=BASE, lw=2.0,
                label="scqubits, g5 = g6 = 0")
        for p in others:
            w, y = series(data[p], key)
            ax.plot(w, np.maximum(y, FLOOR) if logy else y, color=colour[p], lw=1.6,
                    label=label(p))
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(name, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlim(lo - pad, hi + pad)
    axes[-1].set_xlabel("w_p (GHz)", color=INK)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=min(3, len(lab)), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(os.path.basename(os.path.normpath(a.out)), color=INK, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figs, f"g56_strip.{ext}"), dpi=180)
    plt.close(fig)

    lines = ["# g5/g6 study summary", "",
             "| point | rows | median leak | median F | median leak / baseline | "
             "median ΔF vs baseline |", "|---|---|---|---|---|---|"]
    wb, lb = series(base, "leak")
    _, fb = series(base, "F_avg")
    lines.append(f"| baseline | {len(wb)} | {np.median(lb):.3g} | {np.median(fb):.4f} | 1 | 0 |")
    if others:
        fig, ax = plt.subplots(figsize=(8.0, 3.6))
        ax.axhline(0.0, color=BASE, lw=1.0)
        for p in others:
            common = sorted(set(data[p]) & set(base))
            if not common:
                continue
            w = np.array(common)
            ratio = np.log10(np.maximum([data[p][x]["leak"] for x in w], FLOOR)
                             / np.maximum([base[x]["leak"] for x in w], FLOOR))
            dF = np.array([data[p][x]["F_avg"] - base[x]["F_avg"] for x in w])
            ax.plot(w, ratio, color=colour[p], lw=1.6, label=label(p))
            _, lp = series(data[p], "leak")
            _, fp = series(data[p], "F_avg")
            lines.append(f"| {label(p)} | {len(data[p])} | {np.median(lp):.3g} | "
                         f"{np.median(fp):.4f} | {10 ** np.median(ratio):.3g} | "
                         f"{np.median(dF):+.4f} |")
        ax.set_xlabel("w_p (GHz)", color=INK)
        ax.set_ylabel("log10(leak / leak at g5 = g6 = 0)", color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(lo - pad, hi + pad)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=min(3, len(others)),
                  fontsize=8, frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(figs, f"g56_delta.{ext}"), dpi=180)
        plt.close(fig)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
