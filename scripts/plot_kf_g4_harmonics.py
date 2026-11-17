"""Leakage map of the g4 scan with the pump-harmonic resonance ladders labeled (2026-11-16).

Four ladders, each a resonance  (transition frequency) = n w_p  with dressed static energies
(the 16-level H of the scan; spectra cached by plot_kf_g4_first_order.py):

  coupler        |000> -> |001>   w_s = n w_p      (n = 3: the coupler third harmonic, first order)
  qubit 0->1     |000> -> |100>   w_a = n w_p      (qubit B: w_b = w_a + w_p = (n+1) w_p, same line)
  qubit 1->2     |100> -> |200>   w_a + alpha = n w_p   (the leaking qubit subharmonics)
  conversion     |100> -> |001>   w_s - w_a = n w_p     (B: w_s - w_b = (n-1) w_p, same line)

Lines are drive-free (|eta| -> 0) positions; the pulse's Stark shift moves each swept band off
its line. Below --wp-min the ladders are too dense to label (the low-w_p forest).

    plot_kf_g4_harmonics.py [OUT] [--wp-min 0.45]
writes OUT/figs/g4_leak_harmonics.png
"""
import argparse
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LADDERS = [  # name, src, dst, symbol, colour, linestyle
    ("coupler subharmonics  ω_s = n ω_p", (0, 0, 0), (0, 0, 1), "ω_s/{n}", "#2ca7e0", "-"),
    ("qubit subharmonics (0→1)  ω_a = n ω_p  (B: ω_b = (n+1) ω_p)", (0, 0, 0), (1, 0, 0),
     "ω_a/{n}", "#3fd17a", "--"),
    ("qubit subharmonics (1→2, leaking)  ω_a + α = n ω_p", (1, 0, 0), (2, 0, 0),
     "(ω_a+α)/{n}", "#f2c12e", "--"),
    ("qubit–SNAIL conversion  ω_s − ω_a = n ω_p  (B: ω_s − ω_b = (n−1) ω_p)", (1, 0, 0),
     (0, 0, 1), "(ω_s−ω_a)/{n}", "#f0559a", "-."),
]


def ladder_lines(tab, wps, src, dst, wp_min, wp_max):
    """{n: [(g4, w_p)]} for (E_dst - E_src) = n w_p, per g4 row of the cached spectra."""
    out = {}
    for g4, specs in sorted(tab.items()):
        d = np.array([S.get(dst, np.nan) - S.get(src, np.nan) for S in specs])
        for n in range(1, 40):
            f = d - n * wps
            for i in np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
                w0 = wps[i] - f[i] * (wps[i + 1] - wps[i]) / (f[i + 1] - f[i])
                if wp_min <= w0 <= wp_max:
                    out.setdefault(n, []).append((g4, float(w0)))
    return out


def draw_swept(ax, out, tab, wps, wp_min, etas=np.round(np.arange(0, 2.001, 0.05), 2)):
    """Shade, per coupler subharmonic n, the pump range the pulse sweeps: w_s(|eta|)/n from
    |eta| = 0 to the peak 2 (cached in OUT/figs/coupler_swept.json)."""
    import json
    from coupler_stark import swept_subharmonic
    cache = os.path.join(out, "figs", "coupler_swept.json")
    res = json.load(open(cache)) if os.path.exists(cache) else {}
    for g4, specs in sorted(tab.items()):
        dev = os.path.join(out, "g4_" + f"{g4:.2f}".replace(".", "p"), "device.json")
        w01 = float(np.nanmedian([S[(0, 0, 1)] - S[(0, 0, 0)] for S in specs]))
        for n in range(2, 12):
            if w01 / n < wp_min or w01 / n > wps[-1]:
                continue
            k = f"{g4:.2f}|{n}"
            if k not in res:
                e, w = swept_subharmonic(dev, n, w01, etas)
                res[k] = {"eta": e.tolist(), "w_p": w.tolist()}
                json.dump(res, open(cache, "w"))
    byn = {}
    for k, v in res.items():
        g4, n = k.split("|")
        byn.setdefault(int(n), []).append((float(g4), v))
    for n, rows in byn.items():
        rows.sort()
        g = np.array([r[0] for r in rows])
        lo = np.array([min(r[1]["w_p"]) for r in rows])
        hi = np.array([max(r[1]["w_p"]) for r in rows])
        pk = np.array([r[1]["w_p"][-1] for r in rows])
        ax.fill_betweenx(g, lo, hi, color="#2ca7e0", alpha=0.3, lw=0)
        ax.plot(pk, g, color="#2ca7e0", lw=1.2, ls=":")
        for gi, r in zip(g, rows):
            if r[1]["eta"][-1] < 1.999:        # tracking stopped early: mark the cut
                ax.plot(r[1]["w_p"][-1], gi, marker="x", color="#2ca7e0", ms=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="results/g4_scan/kf_g4_scan_eta2_2026-11-10")
    ap.add_argument("--wp-min", type=float, default=0.45)
    ap.add_argument("--stark", action="store_true",
                    help="experimental: shade the Stark-swept coupler subharmonics (coupler-only "
                         "Floquet; its tracking breaks at large |eta|, see coupler_stark.py)")
    a = ap.parse_args()
    tab = pickle.load(open(os.path.join(a.out, "figs", "first_order_spectra.pkl"), "rb"))
    nw = len(next(iter(tab.values())))
    wps = np.round(np.arange(0.01, 2.0401, 0.02), 4)[:nw]

    import plot_kf_g4_valid as P
    data = P.load(a.out)
    g4v = sorted(data)
    wv = sorted({w for g in g4v for w in data[g]})
    wi = {w: i for i, w in enumerate(wv)}
    Z = np.full((len(g4v), len(wv)), np.nan)
    for r, g in enumerate(g4v):
        for w, (L, _t) in data[g].items():
            Z[r, wi[w]] = max(L, 1e-6)
    ew = np.r_[wv[0] - 0.0005, np.array(wv[:-1]) + 0.0005, wv[-1] + 0.0005]
    eg = np.r_[g4v[0] - 0.025, (np.array(g4v[:-1]) + np.array(g4v[1:])) / 2, g4v[-1] + 0.025]

    fig, ax = plt.subplots(figsize=(18, 10))
    pm = ax.pcolormesh(ew, eg, Z, norm=mcolors.LogNorm(1e-4, 1), cmap="magma_r", shading="flat",
                       rasterized=True)
    fig.colorbar(pm, ax=ax, label="leakage", pad=0.01, fraction=0.03)
    handles = []
    for row, (name, src, dst, sym, c, ls) in enumerate(LADDERS):
        lines = ladder_lines(tab, wps, src, dst, a.wp_min, wv[-1])
        for n, pts in sorted(lines.items()):
            pts = sorted(pts)
            g, w = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            third = row == 0 and n == 3
            ax.plot(w, g, color=c, ls=ls, lw=3.0 if third else 1.8)
            lab = sym.format(n=n) + ("\n3rd harmonic" if third else "")
            ax.annotate(lab, (w[-1], 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 4 + 13 * row), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8.5, color=c, fontweight="bold",
                        annotation_clip=False)
        handles.append(plt.Line2D([], [], color=c, ls=ls, lw=2, label=name))
    if a.stark:
        draw_swept(ax, a.out, tab, wps, a.wp_min)
        handles.append(plt.Rectangle((0, 0), 1, 1, fc="#2ca7e0", alpha=0.3,
                                     label="coupler subharmonic swept by the pulse: ω_s(|η|)/n, "
                                           "|η| = 0 → 2 (Stark-shifted; coupler-only Floquet)"))
    ax.axvspan(wv[0], a.wp_min, color="k", alpha=0.25, lw=0)
    ax.text(0.5 * (wv[0] + a.wp_min), 0.3, "dense ladders\n(not labeled)", color="w",
            ha="center", va="bottom", fontsize=8)
    ax.axhline(3.54, color="#2a78d6", ls=":", lw=1)
    ax.set_xlim(wv[0], wv[-1])
    ax.set_ylim(eg[0], eg[-1])
    ax.set_yticks(np.arange(0, 6.01, 0.5))
    ax.set_xlabel("ω_p (GHz)")
    ax.set_ylabel("g4 (MHz)")
    ax.set_title("Uncalibrated gate leakage (|η| = 2.0, 16 coupler levels) with the pump-harmonic "
                 "resonances (dressed, |η| → 0; Stark shift moves bands off their lines)", pad=66)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2,
              fontsize=10, frameon=False)
    fig.tight_layout()
    pth = os.path.join(a.out, "figs", "g4_leak_harmonics.png")
    fig.savefig(pth, dpi=130)
    print(pth)


if __name__ == "__main__":
    main()
