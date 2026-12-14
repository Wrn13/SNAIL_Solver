"""Leakage maps of the g4 scan with the overheated-coupler points marked / removed.

"Overheated" = the 16-level row's top_max > THRESH (population in the top coupler level at
some time in the pulse): the coupler climbed to the truncation edge, so the row is not
converged in coupler levels (see levels_check/ for the 24/32-level re-runs).

Reads OUT/g4_*/ and OUT/lowwp/g4_*/ rows (whatever exists), writes (each also as .pdf)
  OUT/figs/g4_leak_overheated.png   leakage map, overheated points blotted red
  OUT/figs/g4_leak_valid.png        the same map, every point shown with its leakage and no
                                    overheat marking (2026-11-17); --hot-color white/black
                                    paints the overheated points instead
  OUT/figs/g4_leak_threshold.png    green where leakage < --good (1e-2), black elsewhere
Cells not computed yet are light grey.

Usage:  plot_kf_g4_valid.py OUT [--thresh 1e-3]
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

ETA = os.environ.get("KF_ETA", "2.0")      # title labels only (default: the |eta| = 2 scan)
TG = os.environ.get("KF_TG", "69.4")
from matplotlib.patches import Patch  # noqa: E402

KF = float(os.environ.get("KF_KFREE", "3.54"))   # Kerr-free g4 (MHz)


def load(out):
    data = {}
    for d in glob.glob(os.path.join(out, "g4_*")):
        g = os.path.basename(d)
        g4 = float(g.split("_")[1].replace("p", "."))
        for f in (glob.glob(os.path.join(d, "s*of*.jsonl"))
                  + glob.glob(os.path.join(out, "lowwp", g, "s*of*.jsonl"))):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r:
                    data.setdefault(g4, {})[round(r["w_p_GHz"], 3)] = (r["leak"], r["top_max"])
    return data


def kerr(out):
    try:
        t = json.load(open(os.path.join(out, "kerr_table.json")))
        return {round(r["g4_MHz"], 2): np.mean(list(r["K_MHz"].values())) for r in t["rows"]}
    except (OSError, ValueError):
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--thresh", type=float, default=1e-3)
    ap.add_argument("--good", type=float, default=1e-2, help="green below this leakage")
    ap.add_argument("--hot-color", default="none",
                    help="colour painted over the overheated points on g4_leak_valid.png; "
                         "'none' (default, 2026-11-17) shows every point's leakage unmarked")
    a = ap.parse_args()
    data, K = load(a.out), kerr(a.out)
    g4s = np.array(sorted(data))
    ws = np.array(sorted({w for v in data.values() for w in v}))
    # w_p grid from the data: its step (1 MHz for the full maps, 10 MHz for coarse stages -- a fixed
    # 1 MHz grid drew coarse maps as thin stripes) and its range (at least 0.010..2.000 GHz)
    dw = np.diff(ws)
    step = 0.001 if len(dw) == 0 or dw.min() < 0.0015 else round(float(np.median(dw)), 3)
    w0 = min(0.010, ws.min()) if step == 0.001 else ws.min()
    w1 = max(2.000, ws.max())
    wgrid = np.round(np.arange(w0, w1 + step / 2, step), 3)
    col = {w: i for i, w in enumerate(wgrid)}
    L = np.full((len(g4s), len(wgrid)), np.nan)
    T = np.full_like(L, np.nan)
    for i, g in enumerate(g4s):
        for w, (lk, tp) in data[g].items():
            if w in col:
                L[i, col[w]], T[i, col[w]] = lk, tp
    have = ~np.isnan(L)
    hot = have & (T > a.thresh)
    n, nh = int(have.sum()), int(hot.sum())

    ew = np.r_[wgrid - step / 2, wgrid[-1] + step / 2]
    hs = np.median(np.diff(g4s)) / 2 if len(g4s) > 1 else 0.025     # half a grid step
    eg = np.r_[g4s[0] - hs, (g4s[1:] + g4s[:-1]) / 2, g4s[-1] + hs]
    norm = mcolors.LogNorm(1e-4, 1)
    cmap = plt.get_cmap("magma_r").copy()
    # g4 ticks at a step chosen from the range (0.5 MHz for the 0-6 MHz maps) plus the Kerr-free
    # g4; K labels interpolated from kerr_table.json (ticks need not be grid rows)
    span = g4s[-1] - g4s[0]
    raw = span / 14
    e = 10 ** np.floor(np.log10(raw))
    gs = next(m * e for m in (1, 2, 2.5, 5, 10) if m * e >= raw - 1e-12)
    tk = np.arange(np.ceil(g4s[0] / gs) * gs, g4s[-1] + 1e-9, gs)
    tk = sorted([g for g in tk if abs(g - KF) > 0.4 * gs] + [KF])
    kg = np.array(sorted(K))
    kv = np.array([K[g] for g in kg])

    def tlabel(g):
        return f"{g:.2f}" + (f"  (K {np.interp(g, kg, kv):+.0f})" if len(kg) > 1 else "")

    def frame(title, fname, mask_hot, blot):
        fig, ax = plt.subplots(figsize=(14, 7.5))
        ax.set_facecolor("#e6e6e6")                       # not computed yet
        Z = np.ma.masked_invalid(np.maximum(L, 1e-6))
        if mask_hot:
            Z = np.ma.masked_where(hot | ~have, Z)
        else:
            Z = np.ma.masked_where(~have, Z)
        pm = ax.pcolormesh(ew, eg, Z, norm=norm, cmap=cmap, shading="flat", rasterized=True)
        if mask_hot:                                      # overheated points: --hot-color, not grey
            W = np.ma.masked_where(~hot, np.ones_like(L))
            ax.pcolormesh(ew, eg, W, cmap=mcolors.ListedColormap([a.hot_color]), shading="flat",
                          rasterized=True)
        if blot:
            R = np.ma.masked_where(~hot, np.ones_like(L))
            ax.pcolormesh(ew, eg, R, cmap=mcolors.ListedColormap(["#e0201b"]), alpha=0.9,
                          shading="flat", rasterized=True)
        fig.colorbar(pm, ax=ax, label="leakage (uncalibrated gate)", pad=0.01)
        ax.axhline(KF, color="#2a78d6", lw=0.9, ls="--")
        ax.set_yticks(tk)
        ax.set_yticklabels([tlabel(g) for g in tk], fontsize=8)
        ax.set_ylabel("g4 (MHz)   (K = coupler self-Kerr, MHz)")
        ax.set_xlabel("ω_p (GHz)")
        ax.set_xlim(w0 - step / 2, w1 + step / 2)
        ax.set_ylim(eg[0], eg[-1])
        handles = [Patch(color="#e6e6e6", label="not computed yet")]
        if blot:
            handles.insert(0, Patch(color="#e0201b", label=f"overheated coupler ({nh} of {n} points)"))
        if mask_hot:
            handles.insert(0, Patch(facecolor=a.hot_color, edgecolor="0.6",
                                    label=f"overheated coupler ({nh} of {n} points)"))
        handles.append(plt.Line2D([], [], color="#2a78d6", ls="--", label=f"Kerr-free g4 = {KF:g} MHz"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3,
                  frameon=False, fontsize=9)
        ax.set_title(title, fontsize=11)
        fig.tight_layout()
        p = os.path.join(a.out, "figs", fname)
        fig.savefig(p, dpi=150)
        fig.savefig(os.path.splitext(p)[0] + ".pdf")
        plt.close(fig)
        print("->", p)

    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    sub = (f"|η| = {ETA}, 16 coupler levels; overheated = population in the top coupler level "
           f"> {a.thresh:g} during the pulse")
    frame("Uncalibrated gate leakage vs ω_p and g4, overheated couplers in red\n" + sub,
          "g4_leak_overheated.png", mask_hot=False, blot=True)
    paint = a.hot_color.lower() != "none"
    frame((f"Uncalibrated gate leakage vs ω_p and g4, overheated couplers in {a.hot_color}\n" + sub)
          if paint else f"Uncalibrated gate leakage vs ω_p and g4, all points\n|η| = {ETA}, 16 coupler levels",
          "g4_leak_valid.png", mask_hot=paint, blot=False)

    # binary map: leakage < good -> green, else black; not computed -> grey
    good = have & (L < a.good)
    B = np.ma.masked_where(~have, np.where(good, 1.0, 0.0))
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_facecolor("#e6e6e6")
    ax.pcolormesh(ew, eg, B, cmap=mcolors.ListedColormap(["#111111", "#1fa64a"]), vmin=0, vmax=1,
                  shading="flat", rasterized=True)
    ax.axhline(KF, color="#2a78d6", lw=0.9, ls="--")
    ax.set_yticks(tk)
    ax.set_yticklabels([tlabel(g) for g in tk], fontsize=8)
    ax.set_ylabel("g4 (MHz)   (K = coupler self-Kerr, MHz)")
    ax.set_xlabel("ω_p (GHz)")
    ax.set_xlim(w0 - step / 2, w1 + step / 2)
    ax.set_ylim(eg[0], eg[-1])
    ng = int(good.sum())
    handles = [Patch(color="#1fa64a", label=f"leakage < {a.good:g}  ({ng} of {n} points, {ng / max(n, 1):.1%})"),
               Patch(color="#111111", label=f"leakage ≥ {a.good:g}"),
               plt.Line2D([], [], color="#2a78d6", ls="--", label=f"Kerr-free g4 = {KF:g} MHz")]
    if n < have.size:
        handles.insert(2, Patch(color="#e6e6e6", label="not computed yet"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=4,
              frameon=False, fontsize=9)
    ax.set_title(f"Uncalibrated gate: where leakage < {a.good:g}, vs ω_p and g4\n"
                 f"|η| = {ETA}, 16 coupler levels, no calibration (sin³ pulse, t_g = {TG} ns)", fontsize=11)
    fig.tight_layout()
    pth = os.path.join(a.out, "figs", "g4_leak_threshold.png")
    fig.savefig(pth, dpi=150)
    fig.savefig(os.path.splitext(pth)[0] + ".pdf")
    plt.close(fig)
    print("->", pth)


if __name__ == "__main__":
    main()
