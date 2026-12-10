"""Maps of the 1-3 gate g4 sweep (scripts/q13_g4_sweep.sh, leak_sweep_3q_gpu.py rows).

    plot_q13_g4.py OUT [--map results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12]

The pump follows q3 (w_p = q3 - 3.5), so the 2-qubit g4 map (same devices, no spectator) gives
the no-spectator gate at every point; the spectator's effect is the ratio of the two.
Writes, against q3 (x) and g4 (y):
  figs/q13_g4_maps.png/.pdf  four panels: leakage with q2 as spectator; the same gate without it
                         (2-qubit map); log10 of their ratio; transfer with the spectator
  figs/q13_g4_good.png   good gates (leak < 1e-2 and transfer > 0.9), with / without spectator
  summary.md             per g4: points, good points with / without the spectator, median ratio
Cells not computed yet are light grey.
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

KF, Q1, FLOOR, TMIN = 3.54, 3.5, 1e-6, 0.9
BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)


def rows(d, key):
    out = {}
    for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                out[round(r[key], 3)] = r
    return out


def edges(x):
    if len(x) == 1:
        return np.array([x[0] - 0.05, x[0] + 0.05])
    h = np.median(np.diff(x)) / 2
    return np.r_[x[0] - h, (x[1:] + x[:-1]) / 2, x[-1] + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--map", default="results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12")
    ap.add_argument("--q2", type=float, default=3.8, help="spectator frequency (GHz)")
    a = ap.parse_args()
    Q2 = a.q2
    data = {}
    for d in glob.glob(os.path.join(a.out, "g4_*")):
        r = rows(d, "w3_GHz")
        if r:
            data[float(os.path.basename(d).split("_")[1].replace("p", "."))] = (d, r)
    if not data:
        raise SystemExit("no data")
    g4s = np.array(sorted(data))
    qs = np.array(sorted({q for _, r in data.values() for q in r}))
    col = {q: j for j, q in enumerate(qs)}
    L3, T3, L2, T2 = (np.full((len(g4s), len(qs)), np.nan) for _ in range(4))
    for i, g in enumerate(g4s):
        ref = rows(os.path.join(a.map, os.path.basename(data[g][0])), "w_p_GHz")
        for q, r in data[g][1].items():
            j = col[q]
            L3[i, j], T3[i, j] = r["leak"], r["transfer"]
            m = ref.get(round(q - Q1, 3))
            if m is not None:
                L2[i, j], T2[i, j] = m["leak"], m["transfer"]
    eq, eg = edges(qs), edges(g4s)
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)

    def deco(ax, title, top=False):
        for q, lab in ((Q2, "$q_2$"), (4.7, "coupler")):
            ax.axvline(q, color="#2a78d6", lw=0.7, ls=":")
            if top:
                ax.text(q, 0.04, lab, color="#2a78d6", fontsize=8, ha="center",
                        va="bottom", transform=ax.get_xaxis_transform(), bbox=BOX)
        ax.axhline(KF, color="#2a78d6", lw=0.8, ls="--")
        ax.set_facecolor("#e6e6e6")
        ax.set_xlim(eq[0], eq[-1])
        ax.set_ylim(eg[0], eg[-1])
        ax.set_ylabel("$g_4$ (MHz)")
        ax.text(0.006, 0.975, title, transform=ax.transAxes, fontsize=9, ha="left",
                va="top", bbox=BOX)

    mesh = lambda ax, Z, **k: ax.pcolormesh(eq, eg, np.ma.masked_invalid(Z), shading="flat",
                                            rasterized=True, **k)
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(4, 1, figsize=(11, 15), sharex=True,
                             layout="constrained")
    ln = mcolors.LogNorm(1e-4, 1)
    pl = mesh(axes[0], np.maximum(L3, FLOOR), norm=ln, cmap="magma_r")
    deco(axes[0], f"(a) Leakage, spectator $q_2$ = {Q2:g} GHz in $|0\\rangle$", top=True)
    mesh(axes[1], np.maximum(L2, FLOOR), norm=ln, cmap="magma_r")
    deco(axes[1], "(b) Leakage, no spectator (two-qubit $g_4$ map at the same $\\omega_p$)")
    fig.colorbar(pl, ax=axes[:2], label="Leakage", pad=0.01, aspect=40)
    R = np.log10(np.maximum(L3, FLOOR) / np.maximum(L2, FLOOR))
    p = mesh(axes[2], R, norm=mcolors.TwoSlopeNorm(0, -2, 2), cmap="RdBu_r")
    fig.colorbar(p, ax=axes[2], label="$\\log_{10}(L_{\\mathrm{with}\\,q_2} / "
                 "L_{\\mathrm{without}})$", pad=0.01)
    deco(axes[2], "(c) Spectator effect on leakage (red: $q_2$ adds leakage, blue: removes it)")
    p = mesh(axes[3], T3, vmin=0, vmax=1, cmap="viridis")
    fig.colorbar(p, ax=axes[3], label="Transfer $|\\langle 10|U|01\\rangle|^2$", pad=0.01)
    deco(axes[3], "(d) Transfer, spectator present")
    axes[3].set_xlabel("Qubit 3 Frequency $\\omega_3/2\\pi$ (GHz)")
    sec = axes[0].secondary_xaxis("top", functions=(lambda q: q - Q1, lambda w: w + Q1))
    sec.set_xlabel("Pump Frequency $\\omega_p/2\\pi = \\omega_3/2\\pi - 3.5$ (GHz)",
                   labelpad=6)
    axes[0].text(eq[-1] - 0.01, KF + 0.12, "Kerr-free $g_4$", color="#2a78d6", fontsize=7.5,
                 va="bottom", ha="right", bbox=BOX)
    fig.suptitle("1–3 Gate vs Qubit 3 Frequency and $g_4$ (uncalibrated pulse)\n"
                 f"$q_1$ = {Q1:g} GHz, TQ coupler $g_3$ = 60 MHz, $|\\eta|$ = 2.0, "
                 "16 coupler levels, sin³ envelope; dashed: Kerr-free $g_4$ = "
                 f"{KF} MHz", fontsize=10.5)
    fig.savefig(os.path.join(a.out, "figs", "q13_g4_maps.png"), dpi=150)
    fig.savefig(os.path.join(a.out, "figs", "q13_g4_maps.pdf"))
    plt.close(fig)

    G3 = (L3 < 1e-2) & (T3 > TMIN)
    G2 = (L2 < 1e-2) & (T2 > TMIN)
    have = ~np.isnan(L3)
    C = np.where(G3 & G2, 3, np.where(G3, 2, np.where(G2, 1, 0))).astype(float)
    C[~have] = np.nan
    fig, ax = plt.subplots(figsize=(14, 7.5))
    mesh(ax, C, cmap=mcolors.ListedColormap(["#111111", "#e0201b", "#2a78d6", "#1fa64a"]),
         vmin=-0.5, vmax=3.5)
    deco(ax, f"good 1-3 gate (leak < 1e-2 and transfer > {TMIN}), with and without the q2 spectator", top=True)
    ax.set_xlabel("q3 (GHz)")
    ax.legend(handles=[Patch(color="#1fa64a", label=f"good with and without q2 ({int((G3 & G2).sum())})"),
                       Patch(color="#e0201b", label=f"good only without q2: spoiled by it ({int((G2 & ~G3 & have).sum())})"),
                       Patch(color="#2a78d6", label=f"good only with q2 ({int((G3 & ~G2).sum())})"),
                       Patch(color="#111111", label="not good")],
              loc="upper left", bbox_to_anchor=(0, -0.08), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figs", "q13_g4_good.png"), dpi=150)
    plt.close(fig)

    S = ["# 1-3 gate g4 sweep summary\n",
         f"{int(have.sum())} points, {len(g4s)} g4 rows; good = leak < 1e-2 and transfer > {TMIN}; "
         "ratio = leak with q2 / leak without (2-qubit map)\n",
         "| g4 (MHz) | points | good with q2 | good without q2 | spoiled by q2 | median ratio | "
         "best good q3 (leak, transfer) |",
         "|---|---|---|---|---|---|---|"]
    for i, g in enumerate(g4s):
        m = have[i]
        best = "-"
        if G3[i].any():
            j = int(np.argmin(np.where(G3[i], L3[i], np.inf)))
            best = f"{qs[j]:.3f} ({L3[i, j]:.1e}, {T3[i, j]:.3f})"
        S.append(f"| {g:.2f} | {int(m.sum())} | {int(G3[i].sum())} | {int(G2[i][m].sum())} | "
                 f"{int((G2[i] & ~G3[i] & m).sum())} | {10 ** np.nanmedian(R[i]):.2f} | {best} |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
