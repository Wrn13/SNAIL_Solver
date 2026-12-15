#!/usr/bin/env python
"""Gate time vs SNAIL flux bias: t_g = nominal_t_g (full iSWAP, 2A/|eta|, exchange 6 g3 lam_a lam_b |eta|)
with g3 from the SNAIL g_n table, for each |eta| of the flux operating-point sweep.

    plot_flux_gate_time.py OUT [--table CSV] [--template DEV.json] [--etas 2.0,2.2,...]
        [--window 0.52:0.70] [--kf 0.54534]

Writes OUT/figs/gate_time_vs_flux.png and OUT/gate_time_vs_flux.csv.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from snail_solver.tune_up import nominal_t_g   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flux_plot_style as S   # noqa: E402

S.apply()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--table", default="snail_freq_gn_a0.31_n2_m1_LjL1.64nH_Llin1.19nH_C177.8fF.csv")
    ap.add_argument("--template",
                    default="results/g4_scan/kf_g4_scan_tq_g3_100_eta2_2026-11-30/template_device.json")
    ap.add_argument("--etas", default="1.3,1.5,1.8,2.0,2.2,2.4,2.6,2.8,3.0")
    ap.add_argument("--window", default="0.52:0.70")
    ap.add_argument("--kf", type=float, default=0.54534)
    a = ap.parse_args()
    etas = [float(e) for e in a.etas.split(",")]
    w_lo, w_hi = (float(v) for v in a.window.split(":"))

    d = np.genfromtxt(a.table, delimiter=",", skip_header=1, names=True)
    m = (d["phi_ext_over_2pi"] > 0.5) & (d["phi_ext_over_2pi"] < 1.0) & (d["g3_MHz"] > 1.0)
    x, g3 = d["phi_ext_over_2pi"][m], d["g3_MHz"][m]
    dev = json.load(open(a.template))["device"]

    def tg(g3_MHz, eta):
        cfg = dict(dev, g3_GHz=float(g3_MHz) / 1e3)
        return float(nominal_t_g(cfg, eta))

    T = np.array([[tg(g, e) for g in g3] for e in etas])          # (eta, flux)
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    np.savetxt(os.path.join(a.out, "gate_time_vs_flux.csv"), np.c_[x, g3, T.T], delimiter=",",
               fmt="%.6g", comments="",
               header="phi_ext_over_2pi,g3_MHz," + ",".join(f"t_g_eta{e:.1f}_ns" for e in etas))

    g3_kf = float(np.interp(a.kf, x, g3))
    blues = plt.get_cmap("Blues")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    sel = (x >= w_lo - 1e-9) & (x <= w_hi + 1e-9)
    for i, e in enumerate(etas):
        c = blues(0.3 + 0.7 * i / max(1, len(etas) - 1))
        a0.semilogy(x, T[i], color=c, lw=2, label=f"{e:.1f}")
        a1.plot(x[sel], T[i][sel], color=c, lw=2)
        a1.plot([a.kf], [tg(g3_kf, e)], "o", ms=7, color=c, mec="white", mew=1.5, zorder=5)
    a0.axvspan(w_lo, w_hi, color=S.GRID, alpha=0.7, lw=0, zorder=0)
    a0.text((w_lo + w_hi) / 2, 0.97, "simulated\nwindow", transform=a0.get_xaxis_transform(),
            ha="center", va="top", fontsize=10, color=S.INK2)
    for ax in (a0, a1):
        S.clean_axes(ax)
        ax.axvline(a.kf, color=S.KF_COLOR, lw=1.2, ls=":")
        ax.set_xlabel(S.PHI)
    a0.yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000]))
    a0.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a0.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    a0.set_ylabel("Gate time $t_g$ (ns)")
    a0.set_title("Full flux range ($g_3$ > 1 MHz)", loc="left")
    a1.set_title(f"Simulated window {w_lo:.2f}–{w_hi:.2f}", loc="left")
    a1.set_xlim(w_lo - 0.004, w_hi + 0.004)
    lo, hi = tg(g3_kf, etas[-1]), tg(g3_kf, etas[0])
    a1.annotate(f"Kerr-free ($g_3$ = {g3_kf:.1f} MHz)\n$t_g$ = {lo:.0f}–{hi:.0f} ns", (a.kf, hi),
                xytext=(14, 42), textcoords="offset points", va="bottom", fontsize=10,
                color=S.KF_COLOR, bbox=dict(fc="white", ec="none", pad=1.5))
    fig.legend(*a0.get_legend_handles_labels(), title=S.ETA, loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    S.title_block(fig, "Uncalibrated iSWAP gate time vs SNAIL flux bias",
                  rf"$t_g$ from the exchange rate 6 $g_3\,\lambda_a\lambda_b\,|\eta|$ "
                  rf"($\lambda_a$ = {dev['lam_a']}, $\lambda_b$ = {dev['lam_b']}), "
                  r"$g_3$ from the SNAIL table", y=0.98)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figs", "gate_time_vs_flux.png"))
    print(f"Kerr-free Phi {a.kf}: g3 {g3_kf:.3f} MHz, t_g " +
          ", ".join(f"{e:.1f}: {tg(g3_kf, e):.3f} ns" for e in etas))
    i = np.argmax(g3)
    print(f"shortest t_g at max g3 {g3[i]:.2f} MHz (Phi {x[i]:.3f}): "
          + ", ".join(f"{e:.1f}: {T[k, i]:.2f} ns" for k, e in enumerate(etas)))


if __name__ == "__main__":
    main()
