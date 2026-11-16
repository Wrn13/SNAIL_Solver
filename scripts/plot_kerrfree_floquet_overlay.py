"""Kerr-free uncalibrated leakage with the Floquet overlays, one figure set per |eta|,
first-order processes and higher-order (virtual) processes highlighted separately.

- curve: dressed leakage (top) and transfer (bottom), results/leak_sweeps/kerrfree_eta_2026-11-05;
- labels: each peak's Floquet process input -> partner, k pump photons
  (floquet_peaks.py + summarize_floquet_peaks.py on the Kerr-free peaks,
  results/floquet/floquet_peaks_kerrfree_2026-11-06/summary.csv), where the leading partner holds
  >= 50 % (full band) / 30 % (zooms) of the leak;
- bands: coupler multiphoton resonances |000> -> |00n>, k w_p ~ n w_s, that a pulse peaking
  at this |eta| sweeps through (coupler_resonances.py on the Kerr-free Floquet map,
  results/floquet/floquet_wide_kerrfree_2026-11-06/coupler_resonances_eta<eta>.json).

ORDER of a process = the fewest nonlinear vertices (g3 X^3 or g4 X^4) that connect input
and partner while absorbing |k| pump photons. It needs L = |k| + sum_i |dn_i| ladder letters
(one per pump photon, one per quantum gained or lost in A, B or the coupler; extra letters
come in a^dag a pairs). One vertex supplies up to 4 letters, and every further vertex adds
2 net (its virtual intermediate state contracts one pair), so
    order = 1 if L <= 4, else ceil((L - 2) / 2).
Order 1 = a direct (first-order) process, its rate ~ g_n eta^|k| lambda^...; order >= 2 =
a higher-order process through virtual intermediate states (rate ~ product of vertices over
detunings). E.g. |100> -> |200>, k = 2: L = 3, first order; |110> -> |112>, k = 5: L = 7,
third order; 3 w_p -> w_s: L = 4, first order (g4); 5 w_p -> 2 w_s: L = 7, third order.
Because the bands and peaks move with drive (Stark shift), every |eta| gets its own figure.

Writes results/leak_sweeps/kerrfree_eta_2026-11-05/figs/floquet_overlay/leak_vs_wp_eta<eta>[_<lo>_<hi>].png

Usage:  plot_kerrfree_floquet_overlay.py [--etas 1,1.3,1.8,2.2,2.6]
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_leak_sweep as P  # noqa: E402

SWEEP = "results/leak_sweeps/kerrfree_eta_2026-11-05"
MAP = "results/floquet/floquet_wide_kerrfree_2026-11-06"
SUMMARY = "results/floquet/floquet_peaks_kerrfree_2026-11-06/summary.csv"
FIRST, VIRTUAL = "#c0392b", "#2a78d6"          # first order / higher order (virtual)
YMIN, LABEL_Y, YMAX = 1e-7, 2.0, 6e4
SHARE_FULL, SHARE_ZOOM, SEP_FULL, SEP_ZOOM, TOP_FULL = 0.5, 0.3, 0.04, 0.006, 18
BAND_K_MAX = {1: 12, 2: 8}                     # bands drawn: n = 1 up to k 12, n = 2 up to 8


def occ(s):
    """'110' -> (1, 1, 0); '0013' -> (0, 0, 13): A, B, then the coupler takes the rest."""
    return int(s[0]), int(s[1]), int(s[2:])


def order(n_letters):
    return 1 if n_letters <= 4 else math.ceil((n_letters - 2) / 2)


def process_order(inp, partner, k):
    return order(abs(int(k)) + sum(abs(x - y) for x, y in zip(occ(inp), occ(partner))))


def ordinal(m):
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(m, f"{m}th")


def resonances(eta):
    rows = [r for r in csv.DictReader(open(SUMMARY)) if abs(float(r["eta"]) - eta) < 1e-9]
    for r in rows:
        for k in ("w_p_GHz", "leak", "share"):
            r[k] = float(r[k])
        r["k"] = int(r["k"])
        r["order"] = process_order(r["input"], r["partner"], r["k"])
    return rows


def bands(eta):
    path = os.path.join(MAP, f"coupler_resonances_eta{eta:.1f}.json")
    if not os.path.exists(path):
        return []
    out = [b for b in P.load_coupler_bands(path) if b["k"] <= BAND_K_MAX.get(b["n"], 0)]
    for b in out:
        b["order"] = order(b["k"] + b["n"])
    return out


def label_peaks(ax, res, lo, hi):
    full = lo is None
    share, sep = (SHARE_FULL, SEP_FULL) if full else (SHARE_ZOOM, SEP_ZOOM)
    # first-order processes are placed first (leakiest first), higher-order ones fill the
    # gaps: a leakier higher-order neighbour must not crowd out a first-order label
    cand = sorted((r for r in res if r["share"] >= share
                   and (full or lo <= r["w_p_GHz"] <= hi)),
                  key=lambda r: (r["order"] > 1, -r["leak"]))
    picked = []
    n_first = sum(r["order"] == 1 for r in cand)
    for r in cand:
        if full and r["order"] > 1 and len(picked) >= max(TOP_FULL, n_first):
            break
        if all(abs(r["w_p_GHz"] - q["w_p_GHz"]) >= sep for q in picked):
            picked.append(r)
    for r in picked:
        first = r["order"] == 1
        c = FIRST if first else VIRTUAL
        txt = (f"{P._ket(r['input'])}→{P._ket(r['partner'])}, {abs(r['k'])} photon"
               f"{'s' if abs(r['k']) != 1 else ''}  [{ordinal(r['order'])}]")
        ax.plot(r["w_p_GHz"], r["leak"], "o" if first else "D", ms=5 if first else 4.5,
                mfc=c if first else "white", mec=c, mew=1.2, zorder=6)
        ax.plot([r["w_p_GHz"]] * 2, [r["leak"] * 1.15, LABEL_Y], color=c, lw=0.5,
                ls="-" if first else (0, (3, 2)), alpha=0.8, zorder=5)
        ax.text(r["w_p_GHz"], LABEL_Y * 1.1, txt, rotation=90, ha="center", va="bottom",
                fontsize=6.5 if full else 7.5, color=c, zorder=7,
                weight="bold" if first else "normal", style="normal" if first else "italic",
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    ax.axhspan(1.05, YMAX, color="white", zorder=4)
    ax.axhline(1.0, color="0.6", lw=0.5, zorder=4)


def shade_bands(axes, bs, lo, hi):
    full = lo is None
    placed = []
    for b in sorted(bs, key=lambda b: (b["order"], b["n"], b["k"])):
        if not full and (b["hi_GHz"] < lo or b["lo_GHz"] > hi):
            continue
        first = b["order"] == 1
        c = FIRST if first else VIRTUAL
        for a in axes:
            a.axvspan(b["lo_GHz"] - 0.001, b["hi_GHz"] + 0.001, facecolor=c,
                      alpha=0.16 if first else 0.10, lw=0, zorder=0,
                      hatch=None if first else "///", edgecolor=c if not first else None)
        x = 0.5 * (b["lo_GHz"] + b["hi_GHz"])
        if any(abs(x - q) < (0.015 if full else 0.004) for q in placed):
            continue
        placed.append(x)
        lab = f"{b['k']}ω_p→{'' if b['n'] == 1 else b['n']}ω_s [{ordinal(b['order'])}]"
        axes[0].text(x, YMIN * 1.5, lab, rotation=90, ha="center", va="bottom",
                     fontsize=6.5 if full else 7.5, color=c, zorder=7,
                     weight="bold" if first else "normal",
                     path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def figure(d, eta, path, res, bs, lo=None, hi=None):
    fig, ax = plt.subplots(2, 1, figsize=(14, 8.6), sharex=True,
                           gridspec_kw={"height_ratios": [3.4, 1.2]})
    m = np.ones_like(d["w_p_GHz"], bool) if lo is None else \
        (d["w_p_GHz"] >= lo) & (d["w_p_GHz"] <= hi)
    x = d["w_p_GHz"][m]
    ax[0].semilogy(x, np.clip(d["leak"][m], YMIN, 1), lw=0.8, color="0.15")
    ax[1].plot(x, d["transfer"][m], lw=0.8, color="0.15")
    for p in P.peaks(d):
        if lo is None or lo <= p["w_p_GHz"] <= hi:
            ax[0].plot(p["w_p_GHz"], p["leak"], "v", ms=3, color="0.45", zorder=3)
    label_peaks(ax[0], res, lo, hi)
    shade_bands(ax, bs, lo, hi)
    for a in ax:
        for xv, _ in P.LANDMARKS_WITH_BANDS:
            if lo is None or lo <= xv <= hi:
                a.axvline(xv, color="k", lw=0.5, ls=":")
    for xv, lab in P.LANDMARKS_WITH_BANDS:
        if lo is None or lo <= xv <= hi:
            ax[0].text(xv, YMIN * 1.5, " " + lab, fontsize=7, ha="right", va="bottom",
                       rotation=90, color="0.25")
    ax[0].set_ylim(YMIN, YMAX)
    ax[0].set_yticks([10.0 ** e for e in range(-7, 1)])
    ax[0].set_ylabel("dressed leakage")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_ylabel("transfer\n|⟨010|U|100⟩|²")
    ax[1].set_xlabel("pump frequency ω_p / 2π (GHz)")
    ax[0].set_xlim((0.0, float(d["w_p_GHz"].max())) if lo is None else (lo, hi))
    major, minor = (0.1, 0.02) if lo is None else (0.05, 0.01)
    for a in ax:
        a.xaxis.set_major_locator(MultipleLocator(major))
        a.xaxis.set_minor_locator(MultipleLocator(minor))
        a.grid(True, which="major", axis="x", color="0.88", lw=0.5)
    ax[-1].tick_params(axis="x", labelsize=8)
    fig.suptitle(f"Kerr-free coupler (g4 = 3.54 MHz), uncalibrated, |η| = {eta:g}, "
                    f"t_g = {138.89 / eta:.0f} ns, 24 levels"
                 + ("" if lo is None else f"   ({lo:g}–{hi:g} GHz)"), x=0.06, ha="left",
                 y=0.995, fontsize=11)
    handles = [
        Line2D([], [], color=FIRST, marker="o", mfc=FIRST, lw=0.8,
               label="1st-order process (one g3/g4 vertex): bold"),
        Line2D([], [], color=VIRTUAL, marker="D", mfc="white", lw=0.8, ls=(0, (3, 2)),
               label="higher-order, via virtual states: italic, [n] = order"),
        Patch(facecolor=FIRST, alpha=0.3, label="coupler band kω_p→nω_s, 1st order"),
        Patch(facecolor=VIRTUAL, alpha=0.2, hatch="///", edgecolor=VIRTUAL,
              label="coupler band, higher order"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.965), ncol=4,
               fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etas", default="1,1.3,1.8,2.2,2.6")
    a = ap.parse_args()
    data = P.load(SWEEP)
    figs = os.path.join(SWEEP, "figs", "floquet_overlay")
    os.makedirs(figs, exist_ok=True)
    for eta in (float(x) for x in a.etas.split(",")):
        d = next(v for e, v in data.items() if abs(e - eta) < 1e-9)
        res, bs = resonances(eta), bands(eta)
        tag = f"eta{eta:g}".replace(".", "p")
        figure(d, eta, os.path.join(figs, f"leak_vs_wp_{tag}.png"), res, bs)
        for lo, hi in P.BANDS:
            figure(d, eta, os.path.join(figs, f"leak_vs_wp_{tag}_{lo:g}_{hi:g}.png"), res, bs,
                   lo, hi)
        lab = [r for r in res if r["share"] >= SHARE_ZOOM]
        n1 = sum(r["order"] == 1 for r in lab)
        print(f"|eta| = {eta:g}: {len(lab)} labelled peaks ({n1} 1st order, "
              f"{len(lab) - n1} higher), {len(bs)} bands "
              f"({sum(b['order'] == 1 for b in bs)} 1st order)"
              + ("" if bs else "  [band file not ready]"))
    print(figs)


if __name__ == "__main__":
    main()
