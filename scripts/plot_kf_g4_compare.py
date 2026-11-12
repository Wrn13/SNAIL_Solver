"""Current model vs the transmon-quartic model, uncalibrated |eta| = 2 gate, vs (w_p, g4).

Reads the rows of two g4 scans (each: g4_<g>/ and lowwp/g4_<g>/ jsonl) and compares them on
the points the NEW scan has (coarse stage: 10 MHz x 0.1 MHz; full: 1 MHz x 0.05 MHz):
  NEW/figs/compare_threshold.png   green/black (leakage < --good) side by side
  NEW/figs/compare_categories.png  good in both / only current / only new / neither
  NEW/figs/compare_leak.png        log10 leak(new) - log10 leak(current)
  NEW/compare_good_counts.md       good-point counts per g4, both models, on the same points

Usage:  plot_kf_g4_compare.py CURRENT_DIR NEW_DIR [--good 1e-2]
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

KF = 3.54


def load(out):
    data = {}
    for d in glob.glob(os.path.join(out, "g4_*")):
        g = os.path.basename(d)
        g4 = round(float(g.split("_")[1].replace("p", ".")), 2)
        for f in (glob.glob(os.path.join(d, "s*of*.jsonl"))
                  + glob.glob(os.path.join(out, "lowwp", g, "s*of*.jsonl"))):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r:
                    data.setdefault(g4, {})[round(r["w_p_GHz"], 3)] = r["leak"]
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("current")
    ap.add_argument("new")
    ap.add_argument("--good", type=float, default=1e-2)
    a = ap.parse_args()
    old, new = load(a.current), load(a.new)
    ws_new = sorted({w for v in new.values() for w in v})
    fine = len(ws_new) > 400
    step = 0.001 if fine else 0.010
    wgrid = np.round(np.arange(0.010, 2.000 + step / 2, step), 3)
    gmin = 0.05 if fine else 0.1
    g4s = sorted(g for g in new if g in old and (abs(g / gmin - round(g / gmin)) < 1e-6 or g == KF))
    col = {w: i for i, w in enumerate(wgrid)}
    Lo = np.full((len(g4s), len(wgrid)), np.nan)
    Ln = np.full_like(Lo, np.nan)
    for i, g in enumerate(g4s):
        for w, lk in new[g].items():
            if w in col and w in old[g]:
                Ln[i, col[w]], Lo[i, col[w]] = lk, old[g][w]
    have = ~np.isnan(Ln)
    n = int(have.sum())
    go, gn = have & (Lo < a.good), have & (Ln < a.good)
    ew = np.r_[wgrid - step / 2, wgrid[-1] + step / 2]
    gg = np.array(g4s)
    eg = np.r_[gg[0] - gmin / 2, (gg[1:] + gg[:-1]) / 2, gg[-1] + gmin / 2]
    tk = sorted([g for g in g4s if abs(g * 2 - round(g * 2)) < 1e-6 and abs(g - KF) > 0.2] + [KF])
    os.makedirs(os.path.join(a.new, "figs"), exist_ok=True)
    sub = (f"uncalibrated gate, |η| = 2.0, 16 coupler levels; {n} common points "
           f"({'1 MHz' if fine else '10 MHz'} in ω_p, {gmin:g} MHz in g4)")

    def axes_fmt(ax):
        ax.set_facecolor("#e6e6e6")
        ax.axhline(KF, color="#2a78d6", lw=0.9, ls="--")
        ax.set_yticks(tk)
        ax.set_yticklabels([f"{g:.2f}" for g in tk], fontsize=8)
        ax.set_ylabel("g4 (MHz)")
        ax.set_xlim(ew[0], ew[-1])
        ax.set_ylim(eg[0], eg[-1])

    # side by side green/black
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True)
    for ax, G, title in ((axes[0], go, "current model: g3 Φ_S³ + g4 Φ_S⁴ + (α/2) n(n−1)"),
                         (axes[1], gn, "transmon-quartic model: g3 Φ_S³ + g4 Φ_S⁴ + Σ α_i/12 Φ_i⁴")):
        B = np.ma.masked_where(~have, G.astype(float))
        ax.pcolormesh(ew, eg, B, cmap=mcolors.ListedColormap(["#111111", "#1fa64a"]), vmin=0,
                      vmax=1, shading="flat", rasterized=True)
        axes_fmt(ax)
        ax.set_title(f"{title}   —   leakage < {a.good:g}: {int(G.sum())} of {n} "
                     f"({G.sum() / max(n, 1):.1%})", fontsize=10)
    axes[1].set_xlabel("ω_p (GHz)")
    fig.suptitle(sub, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.new, "figs", "compare_threshold.png"), dpi=140)
    plt.close(fig)

    # categories
    cat = np.full(Lo.shape, np.nan)
    cat[have & ~go & ~gn] = 0
    cat[go & ~gn] = 1
    cat[~go & gn & have] = 2
    cat[go & gn] = 3
    cols = ["#111111", "#2a78d6", "#e08a00", "#1fa64a"]
    names = ["bad in both", "good only in current", "good only with transmon quartic", "good in both"]
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.pcolormesh(ew, eg, np.ma.masked_invalid(cat), cmap=mcolors.ListedColormap(cols), vmin=-0.5,
                  vmax=3.5, shading="flat", rasterized=True)
    axes_fmt(ax)
    ax.set_xlabel("ω_p (GHz)")
    counts = [int(np.nansum(cat == k)) for k in range(4)]
    ax.legend(handles=[Patch(color=c, label=f"{nm} ({k})") for c, nm, k in zip(cols, names, counts)]
              + [Patch(color="#e6e6e6", label="not computed yet")],
              loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=9)
    ax.set_title(f"Where leakage < {a.good:g}: current vs transmon-quartic model\n{sub}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.new, "figs", "compare_categories.png"), dpi=140)
    plt.close(fig)

    # log ratio
    R = np.log10(np.maximum(Ln, 1e-9)) - np.log10(np.maximum(Lo, 1e-9))
    fig, ax = plt.subplots(figsize=(14, 7.5))
    pm = ax.pcolormesh(ew, eg, np.ma.masked_invalid(R), cmap="RdBu_r", vmin=-2, vmax=2,
                       shading="flat", rasterized=True)
    fig.colorbar(pm, ax=ax, label="log10 leak(new) − log10 leak(current)   (red: new leaks more)")
    axes_fmt(ax)
    ax.set_xlabel("ω_p (GHz)")
    ax.set_title(f"Leakage change from the transmon quartic\n{sub}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.new, "figs", "compare_leak.png"), dpi=140)
    plt.close(fig)

    L = [f"# Good points (leakage < {a.good:g}) per g4, current vs transmon-quartic model",
         "", sub, "", "| g4 (MHz) | points | good, current | good, new | change | both | only current | only new |",
         "|---|---|---|---|---|---|---|---|"]
    for i, g in enumerate(g4s):
        h = have[i]
        a_, b_ = int(go[i].sum()), int(gn[i].sum())
        L.append(f"| {g:.2f} | {int(h.sum())} | {a_} | {b_} | {b_ - a_:+d} | {int((go[i] & gn[i]).sum())} | "
                 f"{int((go[i] & ~gn[i]).sum())} | {int((gn[i] & ~go[i]).sum())} |")
    open(os.path.join(a.new, "compare_good_counts.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:4]))
    print(f"total good: current {int(go.sum())}, new {int(gn.sum())} of {n}")


if __name__ == "__main__":
    main()
