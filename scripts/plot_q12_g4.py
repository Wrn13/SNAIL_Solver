"""Maps of the 1-2 gate spectator sweep (scripts/q12_g4_sweep.sh, leak_sweep_3q_spec_gpu.py rows).

    plot_q12_g4.py OUT [--map results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12]

Writes, against q3 (the spectator, x) and g4 (y):
  figs/q12_g4_leak.png   leakage of the 1-2 gate; strip on the right = the same gate with no
                         spectator (2-qubit g4 map row at w_p = --wp)
  figs/q12_g4_spec.png   leaked population with the spectator excited / with it in |0>
  summary.md             per g4: 2-qubit leakage, median and fraction < 1e-2 over q3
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

KF, FLOOR = 3.54, 1e-6
WP = 0.3          # pump = q2 - q1 (GHz); --wp


def load(out):
    data = {}
    for d in glob.glob(os.path.join(out, "g4_*")):
        g4 = float(os.path.basename(d).split("_")[1].replace("p", "."))
        for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r:
                    data.setdefault(g4, {})[round(r["spec_GHz"], 3)] = (
                        r["leak"], max(r["spec_exc"]), max(r["leak_cpl"]))
    return data


def two_qubit(mp, g4s):
    """Leakage of the same gate without the spectator: the g4 map's row at w_p = WP."""
    ref = {}
    for g in g4s:
        for f in glob.glob(os.path.join(mp, f"g4_{g:.2f}".replace(".", "p"), "s*of*.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r and abs(r["w_p_GHz"] - WP) < 5e-7:
                    ref[g] = r["leak"]
    return ref


def edges(x):
    if len(x) == 1:
        return np.array([x[0] - 0.05, x[0] + 0.05])
    h = np.median(np.diff(x)) / 2
    return np.r_[x[0] - h, (x[1:] + x[:-1]) / 2, x[-1] + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--map", default="results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12")
    ap.add_argument("--wp", type=float, default=0.3, help="pump = q2 - q1 (GHz)")
    a = ap.parse_args()
    global WP
    WP = a.wp
    data = load(a.out)
    if not data:
        raise SystemExit("no data")
    g4s = np.array(sorted(data))
    qs = np.array(sorted({q for v in data.values() for q in v}))
    col = {q: j for j, q in enumerate(qs)}
    A = np.full((3, len(g4s), len(qs)), np.nan)
    for i, g in enumerate(g4s):
        for q, v in data[g].items():
            A[:, i, col[q]] = v
    ref = two_qubit(a.map, g4s)
    eq, eg = edges(qs), edges(g4s)
    norm = mcolors.LogNorm(1e-4, 1)
    cmap = plt.get_cmap("magma_r")
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)

    def deco(ax):
        for q, lab in ((3.5, "q1"), (round(3.5 + WP, 3), "q2"), (4.7, "coupler")):
            ax.axvline(q, color="#2a78d6", lw=0.7, ls=":")
            ax.text(q, 1.005, lab, color="#2a78d6", fontsize=8, ha="center", va="bottom",
                    transform=ax.get_xaxis_transform())
        ax.axhline(KF, color="#2a78d6", lw=0.8, ls="--")
        ax.set_facecolor("#e6e6e6")
        ax.set_xlim(eq[0], eq[-1])
        ax.set_ylim(eg[0], eg[-1])
        ax.set_yticks(np.arange(0, g4s[-1] + 1e-9, 0.5))
        ax.set_ylabel("g4 (MHz)")

    # leakage map + 2-qubit strip
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(14, 7.5), sharey=True,
                                  gridspec_kw={"width_ratios": [30, 1], "wspace": 0.03})
    pm = ax.pcolormesh(eq, eg, np.ma.masked_invalid(np.maximum(A[0], FLOOR)), norm=norm,
                       cmap=cmap, shading="flat", rasterized=True)
    deco(ax)
    ax.set_xlabel("q3 = spectator frequency (GHz)")
    R = np.array([[max(ref.get(g, np.nan), FLOOR) if g in ref else np.nan] for g in g4s])
    axr.pcolormesh([0, 1], eg, np.ma.masked_invalid(R), norm=norm, cmap=cmap, shading="flat")
    axr.set_facecolor("#e6e6e6")
    axr.set_xticks([0.5])
    axr.set_xticklabels(["no\nq3"], fontsize=8)
    axr.axhline(KF, color="#2a78d6", lw=0.8, ls="--")
    fig.colorbar(pm, ax=[ax, axr], label="leakage of the 1-2 gate (uncalibrated)", pad=0.01)
    ax.set_title(f"1-2 gate (q1 = 3.5, q2 = {3.5 + WP:.3f} GHz, w_p = {WP:g} GHz) with q3 as a spectator in |0>: "
                 "leakage vs q3 and g4\nTQ device g3 = 60 MHz, |η| 2.0, 16 coupler levels, "
                 f"uncalibrated sin³; dashed: Kerr-free g4 = {KF}", fontsize=10)
    fig.savefig(os.path.join(a.out, "figs", "q12_g4_leak.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # split by the spectator
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    for ax, k, t in ((axes[0], 1, "leaked with the spectator q3 excited"),
                     (axes[1], 2, "leaked with q3 in |0> (coupler / pair)")):
        pm = ax.pcolormesh(eq, eg, np.ma.masked_invalid(np.maximum(A[k], FLOOR)), norm=norm,
                           cmap=cmap, shading="flat", rasterized=True)
        deco(ax)
        ax.set_xlabel("q3 = spectator frequency (GHz)")
        ax.set_title(t + " (max over inputs)", fontsize=10)
    axes[1].set_ylabel("")
    fig.colorbar(pm, ax=axes, label="population", pad=0.01)
    fig.savefig(os.path.join(a.out, "figs", "q12_g4_spec.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    S = ["# 1-2 gate spectator sweep summary\n",
         f"{int(np.sum(~np.isnan(A[0])))} points, {len(g4s)} g4 rows, q3 {qs[0]:.3f}..{qs[-1]:.3f}\n",
         "| g4 (MHz) | leak, no q3 | median leak over q3 | best (q3) | fraction leak < 1e-2 |",
         "|---|---|---|---|---|"]
    for i, g in enumerate(g4s):
        L = A[0, i]
        m = ~np.isnan(L)
        if not m.any():
            continue
        j = int(np.nanargmin(L))
        r = f"{ref[g]:.2e}" if g in ref else "-"
        S.append(f"| {g:.2f} | {r} | {np.median(L[m]):.2e} | {L[j]:.1e} ({qs[j]:.3f}) | "
                 f"{np.mean(L[m] < 1e-2):.0%} |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
