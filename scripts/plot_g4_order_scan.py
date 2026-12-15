#!/usr/bin/env python
"""Plots for the SNAIL-order g4 scan (scripts/g4_order_scan.sh).

    plot_g4_order_scan.py OUT                  # maps + summary -> OUT/figs, stats to stdout
    plot_g4_order_scan.py OUT --levels-check   # 16 vs 24 coupler levels (stage L)

Rows: OUT/map/<model>/g4_<v>/s*gpu.jsonl; models and g4 / g5 / g6 / SNAIL Kerr from OUT/devices/rows.json.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flux_plot_style as S   # noqa: E402

S.apply()
COLORS = [S.BLUE, S.ORANGE, S.AQUA, "#f2a600", "#ee7fac", "#008a17"]   # categorical slots, fixed order


def load(d):
    rows = {}
    for f in glob.glob(os.path.join(d, "s*gpu.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                rows[round(r["w_p_GHz"], 6)] = r
    return rows


def model_label(r):
    if r["g5_MHz"] == 0 and r["g6_MHz"] == 0:
        return "$g_3 + g_4$"
    if r["g6_MHz"] == 0:
        return rf"$g_3$–$g_5$, $g_5$ = {r['g5_MHz']:+.2f}".replace("-", "−")
    return (rf"$g_3$–$g_6$, $g_5$ = {r['g5_MHz']:+.2f}, $g_6$ = {r['g6_MHz']:+.3f}"
            .replace("-", "−"))


def levels_check(out):
    meta = json.load(open(os.path.join(out, "devices", "rows.json")))
    out_rows = []
    for d16 in sorted(glob.glob(os.path.join(out, "levels/N16/*/g4_*"))):
        a, b = load(d16), load(d16.replace("/N16/", "/N24/"))
        for w in sorted(set(a) & set(b)):
            out_rows.append((d16.split(os.sep)[-2], os.path.basename(d16), w, b[w]["leak"],
                             abs(a[w]["leak"] - b[w]["leak"]), a[w].get("top_max", np.nan)))
    if not out_rows:
        print("no levels-check rows")
        return
    print(f"16 vs 24 coupler levels, |eta| {meta.get('eta', 2.0)}, {len(out_rows)} points")
    for key in sorted({(m, t) for m, t, *_ in out_rows}):
        s = np.array([r[2:] for r in out_rows if (r[0], r[1]) == key], float)
        ok = s[:, 1] < 1e-2
        print(f"  {key[0]:8s} {key[1]:9s}: max |dleak| {s[:, 2].max():.2e}, median {np.median(s[:, 2]):.2e}; "
              f"where leak24 < 1e-2 ({ok.sum()} pts): max |dleak| "
              f"{s[ok, 2].max() if ok.any() else float('nan'):.2e}, max top(16) "
              f"{np.nanmax(s[ok, 3]) if ok.any() else float('nan'):.2e}")


def maps(out):
    meta = json.load(open(os.path.join(out, "devices", "rows.json")))
    models = list(dict.fromkeys(r["model"] for r in meta["rows"]))
    info, data = {}, {}
    for m in models:
        rs = sorted([r for r in meta["rows"] if r["model"] == m], key=lambda r: r["g4_MHz"])
        got = [(r, load(os.path.join(out, "map", m, r["tag"]))) for r in rs]
        got = [(r, d) for r, d in got if d]
        if got:
            info[m] = rs[0]
            data[m] = got
    if not data:
        print("no map rows yet")
        return
    wps = sorted({w for m in data for _, d in data[m] for w in d})
    wi = {w: i for i, w in enumerate(wps)}
    arr = {}
    for m, got in data.items():
        L = np.full((len(got), len(wps)), np.nan)
        T = np.full_like(L, np.nan)
        for j, (_, d) in enumerate(got):
            for w, r in d.items():
                L[j, wi[w]], T[j, wi[w]] = r["leak"], r["transfer"]
        arr[m] = ([r for r, _ in got], L, T)

    # maps: one column per model, leakage (top) and transfer (bottom)
    ms = list(arr)
    fig, axs = plt.subplots(2, len(ms), figsize=(3.9 * len(ms) + 1.5, 9.5), squeeze=False,
                            sharex=True)
    for k, m in enumerate(ms):
        rows, L, T = arr[m]
        ext = [wps[0], wps[-1], -0.5, len(rows) - 0.5]
        im0 = axs[0, k].imshow(np.clip(L, S.LEAK_MIN, 1), aspect="auto", origin="lower", extent=ext,
                               cmap=S.LEAK_CMAP, norm=S.leak_norm(), interpolation="nearest")
        im1 = axs[1, k].imshow(T, aspect="auto", origin="lower", extent=ext, cmap=S.TRANSFER_CMAP, vmin=0, vmax=1,
                               interpolation="nearest")
        axs[0, k].set_title(model_label(info[m]), fontsize=10.5, loc="left")
        for ax in axs[:, k]:
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([(f"{r['g4_MHz']:.2f}" if r["kerr_free_row"] else f"{r['g4_MHz']:.1f}")
                                .replace("-", "\u2212") for r in rows], fontsize=9)
            ax.tick_params(axis="y", length=0)
            for j, r in enumerate(rows):
                if r["kerr_free_row"]:
                    ax.axhline(j, **S.KF_MAP)
                    ax.get_yticklabels()[j].set_color(S.KF_MAP["color"])
        axs[1, k].set_xlabel(r"$\omega_p/2\pi$ (GHz)")
    axs[0, 0].set_ylabel(r"$g_4$ (MHz)")
    axs[1, 0].set_ylabel(r"$g_4$ (MHz)")
    c0 = fig.colorbar(im0, ax=axs[0].tolist(), extend="min", pad=0.01, fraction=0.025)
    c0.set_label("Leakage")
    c1 = fig.colorbar(im1, ax=axs[1].tolist(), pad=0.01, fraction=0.025)
    c1.set_label(S.TRANSFER)
    fig.legend(handles=[Line2D([], [], **S.KF_MAP,
                               label="Kerr-free $g_4$ of that model (SNAIL $K = 0$)")],
               loc="lower center", bbox_to_anchor=(0.45, -0.03))
    S.title_block(fig, r"Leakage and transfer vs $g_4$ for truncated SNAIL potentials, $|\eta|$ = 2.0",
                  rf"Transmon-quartic coupler · SNAIL {meta['coupler_freq_GHz']:.4f} GHz, "
                  rf"$g_3$ = {meta['g3_MHz']:.2f} MHz (Kerr-free flux $\Phi$ = 0.5453) · "
                  r"$q_1$ = 3.5 GHz, $q_2 = q_1 + \omega_p$", y=0.96)
    fig.savefig(os.path.join(out, "figs", "maps_g4_vs_wp.png"))
    plt.close(fig)

    # summary: usable % and best leakage vs g4, one line per model
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    for k, m in enumerate(ms):
        rows, L, T = arr[m]
        g4 = np.array([r["g4_MHz"] for r in rows])
        good = 100 * np.nanmean((L < 1e-3) & (T > 0.9), axis=1)
        with np.errstate(all="ignore"):
            best = np.nanmin(np.where(T > 0.9, L, np.nan), axis=1)
        c = COLORS[k % len(COLORS)]
        axs[0].plot(g4, good, "o-", color=c, ms=4.5, lw=1.8, label=model_label(info[m]))
        axs[1].semilogy(g4, best, "o-", color=c, ms=4.5, lw=1.8)
        kf = [j for j, r in enumerate(rows) if r["kerr_free_row"]]
        for ax, y in ((axs[0], good), (axs[1], best)):
            ax.plot(g4[kf], y[kf], "D", ms=9, mfc="none", mec=c, mew=1.8, zorder=5)
    for ax in axs:
        S.clean_axes(ax)
        ax.set_xlabel(r"$g_4$ (MHz)")
    axs[0].set_ylim(bottom=0)
    axs[0].set_ylabel(r"Usable $\omega_p$ (%)")
    axs[0].set_title("How much of the pump band works", loc="left")
    axs[1].set_ylabel("Best leakage (transfer > 0.9)")
    axs[1].set_title("Best achievable leakage", loc="left")
    h, lab = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="D", ms=9, mfc="none", mec=S.INK2, mew=1.8))
    lab.append("Kerr-free $g_4$ of that model")
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(1.0, 0.5))
    S.title_block(fig, r"Usable pump band vs $g_4$ for truncated SNAIL potentials, $|\eta|$ = 2.0",
                  r"Usable = leakage < $10^{-3}$ and transfer > 0.9 on the 10 MHz $\omega_p$ grid "
                  r"(0.01–2.00 GHz)", y=0.98)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figs", "summary_vs_g4.png"))
    plt.close(fig)

    # text: per model, usable share overall, and median |log10 leak ratio| vs g3+g4 on common g4 rows
    ref = arr.get("g34")
    for m in ms:
        rows, L, T = arr[m]
        good = (L < 1e-3) & (T > 0.9)
        line = (f"{m:8s} ({model_label(info[m])}): {np.isfinite(L).sum()} pts, usable "
                f"{100 * np.nanmean(good):.2f} %, Kerr-free g4 "
                f"{[r['g4_MHz'] for r in rows if r['kerr_free_row']]}")
        if ref is not None and m != "g34":
            rr = {round(r["g4_MHz"], 4): j for j, r in enumerate(ref[0]) if not r["kerr_free_row"]}
            R = np.array([np.log10(np.maximum(L[j], 1e-9) / np.maximum(ref[1][rr[round(r['g4_MHz'], 4)]], 1e-9))
                          for j, r in enumerate(rows) if round(r["g4_MHz"], 4) in rr])
            if R.size:
                f = np.isfinite(R)
                line += (f"; vs g3+g4: median |log10 ratio| {np.median(np.abs(R[f])):.3f}, "
                         f">10x off at {np.mean(np.abs(R[f]) > 1):.1%}")
        print(line)
    print("figures ->", os.path.join(out, "figs"))


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    levels_check(out) if "--levels-check" in sys.argv else maps(out)
