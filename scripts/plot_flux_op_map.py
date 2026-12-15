#!/usr/bin/env python
"""Plots for the SNAIL flux operating-point leakage maps (scripts/flux_op_sweep.sh).

    plot_flux_op_map.py OUT                  # maps per |eta| + summary -> OUT/figs
    plot_flux_op_map.py OUT --levels-check   # 16 vs 24 coupler levels (stage L), text report

Rows: OUT/map/eta_<e>/phi_<flux>/s*gpu.jsonl; devices and the SNAIL's self-Kerr per row from
OUT/devices/flux_rows.json.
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
from matplotlib.transforms import blended_transform_factory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flux_plot_style as S   # noqa: E402

S.apply()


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
    return [rows[k] for k in sorted(rows)]


def phi_of(d):
    return float(os.path.basename(d)[4:].replace("p", "."))


def levels_check(out):
    good = []
    for d16 in sorted(glob.glob(os.path.join(out, "levels/N16/eta_*/phi_*"))):
        d24 = d16.replace("/N16/", "/N24/")
        a = {r["w_p_GHz"]: r for r in load(d16)}
        b = {r["w_p_GHz"]: r for r in load(d24)}
        for w in sorted(set(a) & set(b)):
            dl = abs(a[w]["leak"] - b[w]["leak"])
            good.append((phi_of(d16), w, b[w]["leak"], dl, a[w]["top_max"]))
    if not good:
        print("no levels-check rows")
        return
    g = np.array(good)
    ok = g[:, 2] < 1e-2
    print(f"16 vs 24 coupler levels, |eta| 3.0, {len(g)} points")
    print(f"  where leak24 < 1e-2 ({ok.sum()} pts): max |leak16 - leak24| = "
          f"{g[ok, 3].max() if ok.any() else float('nan'):.2e}, max top_max(16) = "
          f"{g[ok, 4].max() if ok.any() else float('nan'):.2e}")
    print(f"  all points: max |dleak| = {g[:, 3].max():.2e}, median = {np.median(g[:, 3]):.2e}")
    for phi in sorted(set(g[:, 0])):
        s = g[g[:, 0] == phi]
        print(f"  Phi {phi:.4f}: max |dleak| {s[:, 3].max():.2e} (leak<1e-2: "
              f"{s[s[:, 2] < 1e-2, 3].max() if (s[:, 2] < 1e-2).any() else float('nan'):.2e})")


def maps(out):
    meta = json.load(open(os.path.join(out, "devices", "flux_rows.json")))
    K = {r["tag"]: r for r in meta["rows"]}
    byphi = {round(r["phi"], 6): r for r in meta["rows"]}
    q1 = meta["q1_GHz"]
    kf = [r["phi"] for r in meta["rows"] if abs(r["K_MHz"]) < 0.5]
    etas = sorted(glob.glob(os.path.join(out, "map", "eta_*")))
    summary = {}
    for ed in etas:
        eta = float(os.path.basename(ed)[4:].replace("p", "."))
        dirs = sorted(glob.glob(os.path.join(ed, "phi_*")), key=phi_of)
        data = [(K[os.path.basename(d)]["phi"], load(d)) for d in dirs]
        data = [(p, r) for p, r in data if r]
        if not data:
            continue
        wps = sorted({r["w_p_GHz"] for _, rs in data for r in rs})
        wi = {w: i for i, w in enumerate(wps)}
        phis = [p for p, _ in data]
        L = np.full((len(phis), len(wps)), np.nan)
        T = np.full_like(L, np.nan)
        for j, (_, rs) in enumerate(data):
            for r in rs:
                L[j, wi[r["w_p_GHz"]]] = r["leak"]
                T[j, wi[r["w_p_GHz"]]] = r["transfer"]
        summary[eta] = (phis, wps, L, T)

        draw_map(out, eta, phis, wps, L, T, byphi, kf, q1)

    if not summary:
        print("no map rows yet")
        return
    draw_summary(out, summary, kf)
    print("figures ->", os.path.join(out, "figs"))
    for eta in sorted(summary):
        phis, wps, L, T = summary[eta]
        print(f"|eta| {eta:.1f}: {np.isfinite(L).sum()} points, {len(phis)} flux rows x {len(wps)} w_p")


def draw_map(out, eta, phis, wps, L, T, byphi, kf, q1):
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    ext = [wps[0], wps[-1], -0.5, len(phis) - 0.5]
    im0 = axs[0].imshow(np.clip(L, S.LEAK_MIN, 1), aspect="auto", origin="lower", extent=ext,
                        cmap=S.LEAK_CMAP, norm=S.leak_norm(), interpolation="nearest")
    im1 = axs[1].imshow(T, aspect="auto", origin="lower", extent=ext, cmap=S.TRANSFER_CMAP,
                        vmin=0, vmax=1, interpolation="nearest")
    c0 = fig.colorbar(im0, ax=axs[0], extend="min", pad=0.02, fraction=0.05)
    c0.set_label("Leakage")
    c1 = fig.colorbar(im1, ax=axs[1], pad=0.02, fraction=0.05)
    c1.set_label(S.TRANSFER)
    rp = [round(p, 6) for p in phis]
    xs = [byphi[p]["freq_GHz"] - q1 for p in rp]
    for ax, title in zip(axs, ("Leakage", "Transfer")):
        # q2 = q1 + w_p crosses the SNAIL (coupler) frequency of each row
        ax.plot(xs, range(len(phis)), ls="--", color="white", lw=1.4, path_effects=S.HALO)
        for p in kf:
            if round(p, 6) in rp:
                ax.axhline(rp.index(round(p, 6)), **S.KF_MAP)
        ax.set_xlim(wps[0], wps[-1])
        ax.set_xlabel(S.WP)
        ax.set_title(title, loc="right", fontsize=12)
        ax.tick_params(axis="y", length=0)
    # y axis as a small table: flux | g3 | SNAIL Kerr, one line per simulated row
    ax = axs[0]
    ax.set_yticks(range(len(phis)))
    ax.set_yticklabels([""] * len(phis))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    cols = [(-0.235, "$\\Phi_\\mathrm{ext}/\\Phi_0$", lambda r: f"{r['phi']:.4f}" if
             abs(r["phi"] * 100 - round(r["phi"] * 100)) > 1e-6 else f"{r['phi']:.2f}"),
            (-0.115, "$g_3$\n(MHz)", lambda r: f"{r['g3_MHz']:.1f}"),
            (-0.02, "$K$\n(MHz)", lambda r: f"{r['K_MHz']:+.0f}".replace("-", "\u2212")
             if abs(r["K_MHz"]) >= 0.5 else "0")]
    for x, head, fmt in cols:
        ax.text(x, len(phis) - 0.3, head, transform=tr, ha="right", va="bottom", fontsize=10.5,
                color=S.INK, multialignment="right")
        for j, p in enumerate(rp):
            r = byphi[p]
            kfr = abs(r["K_MHz"]) < 0.5
            ax.text(x, j, fmt(r), transform=tr, ha="right", va="center", fontsize=9.5,
                    color=S.KF_MAP["color"] if kfr else S.INK, fontweight="bold" if kfr else "normal")
    handles = [Line2D([], [], ls="--", color="white", lw=1.4, path_effects=S.HALO,
                      label=r"$q_2 = q_1 + \omega_p$ hits the SNAIL frequency"),
               Line2D([], [], **S.KF_MAP, label="Kerr-free bias ($K = 0$)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    S.title_block(fig, rf"Leakage and transfer vs SNAIL flux bias, $|\eta|$ = {eta:.1f}",
                  rf"Transmon-quartic coupler with $g_3$–$g_6$ from the SNAIL table · "
                  rf"$q_1$ = {q1:g} GHz, $q_2 = q_1 + \omega_p$", y=0.98)
    fig.savefig(os.path.join(out, "figs", f"map_eta_{eta:.1f}".replace(".", "p") + ".png"))
    plt.close(fig)


def draw_summary(out, summary, kf):
    """Per flux row: share of w_p with leak < 1e-3 and transfer > 0.9, and the best leak."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    cmap = plt.get_cmap("Blues")
    es = sorted(summary)
    allphi = sorted({p for e in es for p in summary[e][0]})
    for i, eta in enumerate(es):
        phis, wps, L, T = summary[eta]
        good = 100 * np.nanmean((L < 1e-3) & (T > 0.9), axis=1)
        best = np.nanmin(np.where(T > 0.9, L, np.nan), axis=1)
        c = cmap(0.3 + 0.7 * i / max(1, len(es) - 1))
        axs[0].plot(phis, good, "o-", color=c, ms=4.5, lw=1.8, label=f"{eta:.1f}")
        axs[1].semilogy(phis, best, "o-", color=c, ms=4.5, lw=1.8)
    for ax in axs:
        S.clean_axes(ax)
        for p in kf:
            ax.axvline(p, color=S.KF_COLOR, lw=1.2, ls=":")
        ax.set_xlabel(S.PHI)
        ax.set_xlim(allphi[0] - 0.004, allphi[-1] + 0.004)
    for p in kf:
        axs[0].annotate("Kerr-free", (p, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                        textcoords="offset points", va="top", fontsize=10, color=S.KF_COLOR)
    axs[0].set_ylim(bottom=0)
    axs[0].set_ylabel(r"Usable pump frequencies (% of $\omega_p$ grid)")
    axs[0].set_title("How much of the pump band works", loc="left")
    axs[1].set_ylabel("Best leakage (transfer > 0.9)")
    axs[1].set_title("Best achievable leakage", loc="left")
    fig.legend(*axs[0].get_legend_handles_labels(), title=S.ETA, loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    S.title_block(fig, "Usable flux operating points",
                  r"Usable = leakage < $10^{-3}$ and transfer > 0.9 on the 10 MHz $\omega_p$ grid "
                  r"(0.01–2.00 GHz)", y=0.98)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figs", "summary_vs_flux.png"))
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    levels_check(out) if "--levels-check" in sys.argv else maps(out)
