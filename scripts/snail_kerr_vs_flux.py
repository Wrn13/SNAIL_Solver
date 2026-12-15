"""Self-Kerr of a SNAIL vs external flux, from a g_n table (freq_GHz, g3..g6_MHz per flux).

For every flux point, diagonalize
    H = w a^dag a + g3 X^3 + g4 X^4 + g5 X^5 + g6 X^6,   X = a + a^dag
(the repo's H = sum g_n X^n convention; w = the CSV's linear-mode freq) in a Fock space
and take K = E_2 - 2 E_1 + E_0 of the dressed |0>,|1>,|2> (max-overlap labelling).
This keeps every order and every cross term of g3..g6. Also reported, for comparison:
the leading-order K = 12 g4 - 60 g3^2 / w, and the all-orders K with g5 = g6 = 0.

    python scripts/snail_kerr_vs_flux.py CSV OUTDIR [--levels 60]

Writes OUTDIR/kerr_vs_flux.csv, OUTDIR/kerr_free_points.txt, OUTDIR/figs/kerr_vs_flux.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

C_FULL, C_G34, C_LEAD = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"


def kerr(w, gs, n_levels):
    """(K, w01) in the units of w and gs, for H = w a^dag a + sum_k gs[k] X^(k+3)."""
    ad = np.diag(np.sqrt(np.arange(1, n_levels)), -1)
    X = ad + ad.T
    H = np.diag(w * np.arange(n_levels)).astype(float)
    Xn = X @ X
    for g in gs:
        Xn = Xn @ X
        H += g * Xn
    E, V = np.linalg.eigh(H)
    idx = [int(np.argmax(np.abs(V[k, :]))) for k in range(3)]
    if len(set(idx)) < 3:            # truncation too small to tell |0>,|1>,|2> apart
        return np.nan, np.nan
    e = E[idx]
    return e[2] - 2 * e[1] + e[0], e[1] - e[0]


def zeros(x, y):
    out = []
    for i in range(len(y) - 1):
        if y[i] * y[i + 1] < 0:
            t = y[i] / (y[i] - y[i + 1])
            out.append((x[i] + t * (x[i + 1] - x[i]), i, t))
    return out


def main():
    plt.switch_backend("Agg")   # headless only when run as a script, not on import
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("outdir")
    ap.add_argument("--levels", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.outdir)
    (out / "figs").mkdir(parents=True, exist_ok=True)

    with open(a.csv) as fh:
        header = fh.readline().strip().lstrip("# ")
    d = np.genfromtxt(a.csv, delimiter=",", skip_header=1, names=True)
    x, f = d["phi_ext_over_2pi"], d["freq_GHz"]
    G = np.c_[d["g3_MHz"], d["g4_MHz"], d["g5_MHz"], d["g6_MHz"]]

    rows = []
    for xi, fi, g in zip(x, f, G):
        w = fi * 1e3
        k_lead = 12 * g[1] - 60 * g[0] ** 2 / w
        k_34, _ = kerr(w, [g[0], g[1]], a.levels)
        k_full, w01 = kerr(w, g, a.levels)
        k_conv, _ = kerr(w, g, a.levels + 30)
        rows.append([xi, fi, w01 / 1e3, *g, k_lead, k_34, k_full, k_conv - k_full])
    R = np.array(rows)
    np.savetxt(out / "kerr_vs_flux.csv", R, delimiter=",", comments="",
               fmt="%.8g",
               header="phi_ext_over_2pi,freq_GHz,w01_GHz,g3_MHz,g4_MHz,g5_MHz,g6_MHz,"
                      "K_leading_MHz,K_g3g4_allorders_MHz,K_full_MHz,K_truncation_change_MHz")

    # one flux period
    m = (R[:, 0] >= -1e-9) & (R[:, 0] <= 1 + 1e-9)
    P = R[m]
    px = P[:, 0]
    lines = [f"source: {a.csv}", f"circuit: {header}",
             f"Fock levels {a.levels}; max |K change| at {a.levels + 30} levels: "
             f"{np.abs(P[:, 10]).max():.2e} MHz", ""]
    zf = []
    for col, name in [(9, "full (g3-g6, all orders)"), (8, "g3+g4 all orders"),
                      (7, "leading 12g4-60g3^2/w")]:
        lines.append(f"{name}: K min {P[:, col].min():.2f} MHz at {px[P[:, col].argmin()]:.3f}, "
                     f"max {P[:, col].max():.2f} MHz at {px[P[:, col].argmax()]:.3f}")
        for z, i, t in zeros(px, P[:, col]):
            L = lambda c: P[i, c] + t * (P[i + 1, c] - P[i, c])
            s = (P[i + 1, col] - P[i, col]) / (px[i + 1] - px[i]) / 1e3
            lines.append(f"  Kerr-free Phi/Phi0 = {z:.4f}: f = {L(1):.4f} GHz, w01 = {L(2):.4f} GHz, "
                         f"g3 = {L(3):.2f}, g4 = {L(4):.3f}, g5 = {L(5):.4f}, g6 = {L(6):.5f} MHz, "
                         f"dK/dPhi = {s:.2f} MHz/mPhi0")
            if col == 9:
                zf.append((z, L(2)))
    (out / "kerr_free_points.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: frequency (top) and Kerr (bottom), shared flux axis, no dual y-axis
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.5, 6.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 2.2]})
    for ax in (a0, a1):
        ax.grid(True, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for z, _ in zf:
            ax.axvline(z, color=INK2, lw=0.8, ls=(0, (3, 3)))

    a0.plot(px, P[:, 2], color=C_FULL, lw=2, label="dressed ω01")
    a0.plot(px, P[:, 1], color=INK2, lw=1.2, ls="--", label="linear mode (CSV)")
    a0.set_ylabel("frequency (GHz)")
    a0.legend(frameon=False, loc="lower left", fontsize=9)

    a1.axhline(0, color=INK2, lw=0.8)
    a1.plot(px, P[:, 7], color=C_LEAD, lw=2, label="leading order: 12g4 − 60g3²/ω")
    a1.plot(px, P[:, 8], color=C_G34, lw=2, label="g3, g4 only, all orders")
    a1.plot(px, P[:, 9], color=C_FULL, lw=2.4, label="g3–g6, all orders (full)")
    for z, _ in zf:
        a1.plot([z], [0], "o", ms=8, color=C_FULL, mec="white", mew=2, zorder=5)
        left = z < 0.5
        a1.annotate(f"K = 0 at\n{z:.4f} Φ0", (z, 0), xytext=(-10 if left else 10, 8),
                    textcoords="offset points", ha="right" if left else "left",
                    fontsize=8.5, color=INK)

    # inset: the three models' zero crossings near the left Kerr-free point
    if zf:
        z0 = zf[0][0]
        ins = a1.inset_axes([0.68, 0.38, 0.3, 0.34])
        w_ = (px > z0 - 0.012) & (px < z0 + 0.012)
        ins.axhline(0, color=INK2, lw=0.8)
        for col, c, lw in [(7, C_LEAD, 1.6), (8, C_G34, 1.6), (9, C_FULL, 2)]:
            ins.plot(px[w_], P[w_, col], color=c, lw=lw)
            for z, _, _ in zeros(px[w_], P[w_, col]):
                ins.plot([z], [0], "o", ms=6, color=c, mec="white", mew=1.5, zorder=5)
        ins.set_xlim(z0 - 0.012, z0 + 0.012)
        ins.set_ylim(-20, 20)
        ins.tick_params(labelsize=7, colors=INK2)
        ins.yaxis.tick_right()
        ins.grid(True, color=GRID, lw=0.6)
        ins.set_title("zoom: Kerr-free crossings (MHz)", fontsize=8, color=INK)
        a1.indicate_inset_zoom(ins, edgecolor=INK2, alpha=0.6)
    imin = P[:, 9].argmin()
    a1.annotate(f"{P[imin, 9]:.1f} MHz", (px[imin], P[imin, 9]), xytext=(-10, -14),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    imax = P[:, 9].argmax()
    a1.annotate(f"{P[imax, 9]:.1f} MHz", (px[imax], P[imax, 9]), xytext=(10, 2),
                textcoords="offset points", ha="left", fontsize=8.5, color=INK)
    a1.set_xlabel("Φ_ext / Φ0")
    a1.set_ylabel("self-Kerr K = E2 − 2E1 + E0 (MHz)")
    a1.set_xlim(0, 1)
    a1.legend(frameon=False, loc="upper left", fontsize=9)

    fig.suptitle("SNAIL self-Kerr vs flux", x=0.08, ha="left", fontsize=12, color=INK)
    fig.text(0.08, 0.95, header.replace(", null_flux", "\nnull_flux"), fontsize=7.5,
             color=INK2, ha="left", va="top")
    fig.text(0.08, 0.01, f"Taylor model to X^6, {a.levels} Fock levels; ω = CSV linear-mode "
             "frequency. Dashed verticals: full-model Kerr-free flux.",
             fontsize=7.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(out / "figs" / "kerr_vs_flux.png", dpi=150)
    print("wrote", out / "figs" / "kerr_vs_flux.png")


if __name__ == "__main__":
    main()
