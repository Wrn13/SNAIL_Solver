"""Plots for the uncalibrated g4 scan around the Kerr-free point (kf_g4_scan.sh).

Reads OUT/g4_*/s*of*.jsonl and OUT/lowwp/g4_*/s*of*.jsonl (leak_sweep.py rows) and OUT/kerr_table.json, writes:
  OUT/figs/g4_maps.png/.pdf   leakage (log) and transfer vs (w_p, g4), heat maps
  OUT/figs/g4_lines.png/.pdf  leakage and transfer vs w_p, one line per g4
  OUT/figs/g4_bands.png/.pdf  per band: median and best leakage, median transfer vs g4
  OUT/summary.txt            the band table

Usage:  plot_kf_g4_scan.py OUT
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KFREE = float(os.environ.get("KF_KFREE", "3.54"))   # Kerr-free g4 (MHz) marked on the maps
ETA = os.environ.get("KF_ETA", "2.0")      # title labels only (default: the |eta| = 2 scan)

BANDS = [(1.50, 1.55), (1.63, 1.69), (1.76, 1.80), (1.80, 1.88), (1.88, 1.96), (1.96, 2.00)]
HEAT = (1.55, 1.63)          # w_s/n coupler-heating band, shaded
FLOOR = 1e-6


def load(out):
    data = {}
    for d in sorted(glob.glob(os.path.join(out, "g4_*"))):
        m = re.search(r"g4_(\d+)p(\d+)", d)
        if not m:
            continue
        g4 = float(f"{m.group(1)}.{m.group(2)}")
        rows = {}
        # calibration band rows in g4_<g>/, the w_p < 1.5 GHz extension in lowwp/g4_<g>/
        files = glob.glob(os.path.join(d, "s*of*.jsonl")) + glob.glob(
            os.path.join(out, "lowwp", os.path.basename(d), "s*of*.jsonl"))
        for f in files:
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r:
                    rows[round(r["w_p_GHz"], 3)] = r
        if rows:
            w = np.array(sorted(rows))
            data[g4] = dict(w=w, leak=np.array([rows[x]["leak"] for x in w]),
                            transfer=np.array([rows[x]["transfer"] for x in w]),
                            top=np.array([rows[x]["top_max"] for x in w]))
    return data


def kerr(out):
    try:
        t = json.load(open(os.path.join(out, "kerr_table.json")))
    except (OSError, ValueError):
        return {}
    return {round(r["g4_MHz"], 2): np.mean(list(r["K_MHz"].values())) for r in t["rows"]}


def nice_step(span, n=14):
    """Smallest of 0.25/0.5/1/2/2.5/5 x 10^k giving at most ~n ticks over span."""
    raw = span / n
    e = 10 ** np.floor(np.log10(raw))
    return next(m * e for m in (1, 2, 2.5, 5, 10) if m * e >= raw - 1e-12)


def glabel(g4, K):
    k = K.get(round(g4, 2))
    return f"g4 = {g4:.2f}" + (f" (K {k:+.1f})" if k is not None else "")


def main():
    out = sys.argv[1]
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    data, K = load(out), kerr(out)
    if not data:
        sys.exit("no data")
    g4s = sorted(data)
    w = data[g4s[0]]["w"]
    full = [g for g in g4s if np.array_equal(data[g]["w"], w)]

    # ---- heat maps ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
    edges_w = np.r_[w - 0.0005, w[-1] + 0.0005]
    gg = np.array(full)
    hs = np.median(np.diff(gg)) / 2 if len(gg) > 1 else 0.05      # half a grid step
    edges_g = np.r_[gg[0] - hs, (gg[1:] + gg[:-1]) / 2, gg[-1] + hs] if len(gg) > 1 \
        else np.array([gg[0] - hs, gg[0] + hs])
    L = np.array([np.maximum(data[g]["leak"], FLOOR) for g in full])
    T = np.array([data[g]["transfer"] for g in full])
    p0 = axes[0].pcolormesh(edges_w, edges_g, L, norm=mcolors.LogNorm(1e-4, 1), cmap="magma_r")
    fig.colorbar(p0, ax=axes[0], label="leakage", pad=0.07)
    p1 = axes[1].pcolormesh(edges_w, edges_g, T, vmin=0, vmax=1, cmap="viridis")
    fig.colorbar(p1, ax=axes[1], label="transfer |⟨010|U|100⟩|²", pad=0.07)
    kg = np.array(sorted(K))
    kv = np.array([K[g] for g in kg])
    for ax in axes:
        # left: g4 at a step chosen from the g4 range (0.5 MHz for the 0-6 MHz maps);
        # right: the coupler self-Kerr K(g4) from kerr_table.json, over its whole range
        ax.set_ylabel("g4 (MHz)")
        gs = nice_step(gg[-1] - gg[0])
        ax.set_yticks(np.arange(np.ceil(gg[0] / gs) * gs, gg[-1] + 1e-9, gs))
        ax.set_ylim(edges_g[0], edges_g[-1])
        ax.axhline(KFREE, color="w", lw=0.8, ls="--")
        ax.text(0.995, KFREE, f"K = 0 (g4 = {KFREE:g})", color="w", fontsize=7, ha="right", va="bottom",
                transform=ax.get_yaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.15", fc="k", ec="none", alpha=0.55))
        if len(kg) > 1:
            sec = ax.secondary_yaxis("right", functions=(lambda g: np.interp(g, kg, kv),
                                                         lambda k: np.interp(k, kv, kg)))
            kmin, kmax = np.interp(edges_g[[0, -1]], kg, kv)
            ks = nice_step(kmax - kmin)
            sec.set_yticks(np.arange(np.ceil(kmin / ks) * ks, kmax + 1e-9, ks))
            sec.set_ylabel("coupler self-Kerr K (MHz)")
    axes[1].set_xlabel("ω_p (GHz)")
    fig.suptitle(f"Uncalibrated gate, |η| = {ETA}, 16 coupler levels: leakage and transfer vs "
                 "ω_p and g4", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "g4_maps.png"), dpi=140)
    fig.savefig(os.path.join(figs, "g4_maps.pdf"))
    plt.close(fig)

    # ---- line plots -----------------------------------------------------------------
    cmap = plt.get_cmap("coolwarm")
    G0, G1 = min(g4s), max(g4s)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
    for g in g4s:
        c = "k" if abs(g - KFREE) < 1e-6 else cmap((g - G0) / (G1 - G0))
        lw = 1.4 if abs(g - KFREE) < 1e-6 else 0.7
        d = data[g]
        axes[0].semilogy(d["w"], np.maximum(d["leak"], FLOOR), color=c, lw=lw)
        axes[1].plot(d["w"], d["transfer"], color=c, lw=lw)
    axes[0].set_ylim(1e-5, 1.5)
    axes[0].set_ylabel("leakage")
    axes[1].set_ylabel("transfer")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("ω_p (GHz)")
    for ax in axes:
        ax.axvspan(*HEAT, color="0.85", zorder=0)
        ax.grid(True, color="0.9", lw=0.6)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(G0, G1))
    fig.colorbar(sm, ax=axes, label="g4 (MHz)", pad=0.01)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.93, bottom=0.07, hspace=0.08)
    fig.suptitle(f"Uncalibrated gate, |η| = {ETA}: one line per g4 (black: Kerr-free; grey "
                 "band: ω_s/n coupler heating)", fontsize=10)
    fig.savefig(os.path.join(figs, "g4_lines.png"), dpi=140)
    fig.savefig(os.path.join(figs, "g4_lines.pdf"))
    plt.close(fig)

    # ---- band summary ---------------------------------------------------------------
    S = [f"Uncalibrated |eta| = {ETA} gate vs g4; K = dressed coupler self-Kerr (MHz, mean "
         f"over w_p in kerr_table.json)\n"]
    stats = {}
    for lo, hi in BANDS:
        S.append(f"band {lo:.2f}-{hi:.2f} GHz")
        S.append(f"  {'g4':>6}{'K':>7}{'med leak':>10}{'best leak':>10}{'@':>7}"
                 f"{'med transf':>11}{'#leak<1e-3':>11}")
        for g in g4s:
            d = data[g]
            m = (d["w"] >= lo - 1e-9) & (d["w"] <= hi + 1e-9)
            if not m.any():
                continue
            i = np.argmin(d["leak"][m])
            st = (np.median(d["leak"][m]), d["leak"][m][i], np.median(d["transfer"][m]))
            stats.setdefault((lo, hi), []).append((g, *st))
            k = K.get(round(g, 2), np.nan)
            S.append(f"  {g:>6.2f}{k:>+7.1f}{st[0]:>10.1e}{st[1]:>10.1e}{d['w'][m][i]:>7.3f}"
                     f"{st[2]:>11.3f}{int(np.sum(d['leak'][m] < 1e-3)):>11d}")
        S.append("")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S))
    print("\n".join(S))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for j, ((lo, hi), rows) in enumerate(stats.items()):
        r = np.array(rows)
        c = plt.get_cmap("tab10")(j)
        axes[0].semilogy(r[:, 0], r[:, 1], "-o", color=c, ms=3, label=f"{lo:.2f}-{hi:.2f}")
        axes[0].semilogy(r[:, 0], r[:, 2], ":", color=c)
        axes[1].plot(r[:, 0], r[:, 3], "-o", color=c, ms=3)
    axes[0].set_ylabel("leakage: median (solid), best (dotted)")
    axes[1].set_ylabel("median transfer")
    for ax in axes:
        ax.set_xlabel("g4 (MHz)")
        ax.axvline(KFREE, color="k", lw=0.8, ls="--")
        ax.grid(True, color="0.9", lw=0.6)
    axes[0].legend(title="band (GHz)", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "g4_bands.png"), dpi=140)
    fig.savefig(os.path.join(figs, "g4_bands.pdf"))
    plt.close(fig)
    print("->", figs)
    # overheated-coupler maps (scripts/plot_kf_g4_valid.py), redrawn with every refresh
    import subprocess
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "plot_kf_g4_valid.py"), out], check=False)
    # good-frequency table per g4 (scripts/kf_g4_good_table.py)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "kf_g4_good_table.py"), out], check=False,
                   stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
