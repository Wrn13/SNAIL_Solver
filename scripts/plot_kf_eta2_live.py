"""Live plot of the Kerr-free |eta| = 2.0, 16-level calibration (chain_kf_eta2_calib.sh).

Reads every finished column JSON under ROOT (the run dir) and LIVE (columns pulled from the
boxes by scripts/plot_kf_eta2_live.sh), de-duplicated by (pass, w_p). Coherent infidelity
(no T1/T2, 1 - F_avg) vs w_p for three pulses at each column's calibrated operating point:
bare (pass A's `flat`: same envelope, length and amplitude, no chirp), ridge chirp (pass A) and
chirp + fixed subharm-leak DRAG (pass C; hi, peaks_hi, lo_passC = the band w_p < 1.69 GHz,
scripts/kf_eta2_lo_passC.sh, and mid_passC = 1.69-1.75 GHz, scripts/kf_eta2_mid_passC.sh; its
control column at 1.685 GHz is skipped here so lo_passC's stays the plotted one). The pass C line breaks across its gaps > 15 MHz (by design);
bare / pass A lines bridge columns not yet finished. The w_p ~ w_s/3
coupler-heating band is shaded.

Top strip: one label per SPIKE of the calibrated curve (local maxima of the pass A coherent
infidelity, >= 1.3x the lowest point within +-3 columns, outside the heating band), named by the
Kerr-free uncalibrated Floquet process (results/floquet/floquet_peaks_kerrfree_2026-11-06/summary.csv,
|eta| = 1.8 or 2.2, processes holding >= 30 % of that peak's leak) within +-5 MHz, nearest first;
"no Floquet ID" when none. Every 1.80-1.96 GHz spike lies within 1-4 MHz of an uncalibrated
leakage peak (results/leak_sweeps/kerrfree_eta_2026-11-05); only part of those were run through the Floquet
process ID, and leakage is only ~30 % of the calibrated infidelity there (the rest stays in the
computational space). First order bold black, higher order italic grey. Also marked (purple,
dotted): the A two-pump subharmonics the fixed DRAG set targets, at their bare positions; a
leakage map cannot see them (|1> -> |0> stays computational).

Leakage is drawn in a separate figure, live_leakage.png next to OUT: leakage out of the
computational space for the same three pulses (bare = pass A `flat`), same colours.

    plot_kf_eta2_live.py [ROOT] [--live DIR] [--out PNG]
"""
import argparse
import glob
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import matplotlib.patheffects as pe
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_kerrfree_floquet_overlay as O  # noqa: E402  (process_order, ordinal, _ket)

R = "results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06"
PARTS = ("hi", "lo", "peaks_hi", "peaks_lo", "lo_passC", "mid_passC")
PASSES = ("passA_fine", "passC_fine")
#: (label, colour, pass dir, value) per plotted series
SERIES = (("bare, calibrated (no chirp)", "#e08a00", "bare_calib",
           lambda d: d.get("infidelity_coherent")),
          ("chirp removed (chirped operating point)", "#f2c27a", "passA_fine",
           lambda d: 1.0 - d["flat"]["F_avg"] if d.get("flat") else None),
          ("ridge chirp (pass A)", "#2a78d6", "passA_fine",
           lambda d: d.get("infidelity_coherent")),
          ("ridge chirp × s, joint fit (s, offset, length)", "#1d3a6e", "chirp_scale",
           lambda d: d.get("infidelity_coherent")),
          ("ridge chirp + DRAG (pass C)", "#c0392b", "passC_fine",
           lambda d: d.get("infidelity_coherent")))
#: same three pulses, leakage out of the computational space (separate figure, live_leakage.png)
LEAK_SERIES = (("bare, calibrated (no chirp)", "#e08a00", "bare_calib",
                lambda d: (d.get("fidelity") or {}).get("leakage")),
               ("chirp removed (chirped operating point)", "#f2c27a", "passA_fine",
                lambda d: (d.get("flat") or {}).get("leakage")),
               ("ridge chirp (pass A)", "#2a78d6", "passA_fine",
                lambda d: (d.get("fidelity") or {}).get("leakage")),
               ("ridge chirp × s, joint fit (s, offset, length)", "#1d3a6e", "chirp_scale",
                lambda d: (d.get("fidelity") or {}).get("leakage")),
               ("ridge chirp + DRAG (pass C)", "#c0392b", "passC_fine",
                lambda d: (d.get("fidelity") or {}).get("leakage")))
SWEEP = "results/leak_sweeps/kerrfree_eta_2026-11-05"           # uncalibrated Kerr-free leak sweep
SWEEP_ETAS = {}                                   # uncalibrated overlay off
GAP_GHZ = 0.015
FLOQUET = "results/floquet/floquet_peaks_kerrfree_2026-11-06/summary.csv"
FL_ETAS, FL_SHARE, FL_MATCH, SPIKE_REL = (1.8, 2.2), 0.3, 0.005, 1.3
NOID_C = "#b0b0b0"
FIRST_C, VIRT_C, DRAG_C = "#111111", "#777777", "#8e44ad"
#: (w_p, label) of the DRAG-targeted A subharmonics, bare: 2 w_p = w_a and 2 w_p = w_a + alpha_a
DRAG_TARGETS = ((1.750, "A |1⟩→|0⟩, 2 photons (DRAG target)"),
                (1.690, "A |1⟩→|2⟩, 2 photons (DRAG target)"))


def floquet_rows():
    import csv
    rows = []
    for r in csv.DictReader(open(FLOQUET)):
        eta = float(r["eta"])
        if not any(abs(eta - e) < 1e-9 for e in FL_ETAS) or float(r["share"]) < FL_SHARE:
            continue
        rows.append(dict(eta=eta, w_fl=float(r["w_p_GHz"]), leak=float(r["leak"]),
                         inp=r["input"], partner=r["partner"], k=int(r["k"]),
                         order=O.process_order(r["input"], r["partner"], int(r["k"]))))
    return rows


def spikes(w, y):
    """Indices of local maxima >= SPIKE_REL x the lowest point within +-3 columns."""
    out = []
    for j in range(1, len(y) - 1):
        if HEAT[0] <= w[j] <= HEAT[1]:
            continue
        if y[j] > y[j - 1] and y[j] >= y[j + 1] and \
                y[j] >= SPIKE_REL * np.min(y[max(0, j - 3):j + 4]):
            out.append(j)
    return out


def spike_labels(w, y):
    fl = floquet_rows()
    picked = []
    for j in spikes(w, y):
        near = sorted((r for r in fl if abs(r["w_fl"] - w[j]) <= FL_MATCH),
                      key=lambda r: abs(r["w_fl"] - w[j]))
        lab = dict(near[0]) if near else dict(order=None)
        lab["w"] = float(w[j]); lab["y"] = float(y[j])
        picked.append(lab)
    # one label per process, at its strongest spike, with the span of all its spikes
    # (the fringes of one crossing); unidentified spikes stay one label each
    groups = {}
    for lab in picked:
        key = ((lab["inp"], lab["partner"], lab["k"]) if lab["order"] is not None
               else ("noid", lab["w"]))
        groups.setdefault(key, []).append(lab)
    out = []
    for g in groups.values():
        top = dict(max(g, key=lambda r: r["y"]))
        top["span"] = (min(r["w"] for r in g), max(r["w"] for r in g))
        top["n"] = len(g)
        out.append(top)
    return out


def draw_labels(strip, ax, picked):
    halo = [pe.withStroke(linewidth=2, foreground="white")]
    for r in picked:
        if r["order"] is None:
            c, ls, txt, first = NOID_C, (0, (1, 2)), f"{r['w']:.3f}: no Floquet ID", False
        else:
            first = r["order"] == 1
            c = FIRST_C if first else VIRT_C
            ls = "-" if first else (0, (3, 2))
            txt = (f"{O.P._ket(r['inp'])}→{O.P._ket(r['partner'])}, {abs(r['k'])} photon"
                   f"{'s' if abs(r['k']) != 1 else ''} [{O.ordinal(r['order'])}]"
                   + (f"  ×{r['n']} fringes" if r["n"] > 1 else ""))
        strip.plot([r["w"]] * 2, [0, 0.12], color=c, lw=0.7, ls=ls)
        if r.get("n", 1) > 1:
            strip.plot(r["span"], [0.02, 0.02], color=c, lw=3, alpha=0.35,
                       solid_capstyle="butt")
        strip.text(r["w"], 0.15, txt, rotation=90, ha="center", va="bottom", fontsize=6,
                   color=c, weight="bold" if first else "normal",
                   style="normal" if first else "italic", path_effects=halo)
        ax.plot([r["w"]] * 2, [r["y"] * 1.08, 1.0], color=c, lw=0.6, ls=ls, alpha=0.5,
                zorder=1)
    for w, txt in DRAG_TARGETS:
        strip.plot([w] * 2, [0, 0.12], color=DRAG_C, lw=0.9, ls=":")
        strip.text(w, 0.15, txt, rotation=90, ha="center", va="bottom", fontsize=6.5,
                   color=DRAG_C, weight="bold", path_effects=halo)
        ax.axvline(w, color=DRAG_C, lw=0.8, ls=":", alpha=0.6, zorder=1)
HEAT = (1.55, 1.63)
TOTAL_COLS = {"hi": 51, "lo": 50, "peaks_hi": 99, "peaks_lo": 52, "lo_passC": 60, "mid_passC": 21}


def load(root, live):
    cols = {}
    for base in [root] + sorted(glob.glob(os.path.join(live, "*"))):
        for part in PARTS:
            for p in PASSES:
                for f in glob.glob(os.path.join(base, part, p, "columns", "col_*.json")):
                    try:
                        d = json.load(open(f))
                    except (OSError, ValueError):
                        continue                       # half-written by rsync
                    if part == "mid_passC" and (p != "passC_fine" or d["w_p_GHz"] < 1.69 - 1e-9):
                        continue                       # seeded pass A copies / control column
                    cols[(p, part, round(d["w_p_GHz"], 4))] = d
    # independently calibrated bare pulse (scripts/calibrate_bare.py)
    # and the ridge chirp with a fitted scale (scripts/calibrate_chirp_scale.py)
    for sub in ("bare_calib", "chirp_scale"):
        for f in glob.glob(os.path.join(root, sub, "columns", "col_*.json")):
            try:
                d = json.load(open(f))
            except (OSError, ValueError):
                continue
            cols[(sub, sub, round(d["w_p_GHz"], 4))] = d
    return cols


def plot_series(ax, cols, series):
    for lab, c, p, val in series:
        pts = {}
        for k, d in cols.items():
            if k[0] != p or not d.get("ok"):
                continue
            v = val(d)
            if v is not None and v > 0:
                pts[k[2]] = v
        if not pts:
            continue
        w = np.array(sorted(pts)); y = np.array([pts[x] for x in w])
        # break only pass C, whose heating-band gap is by design; pass A gaps are columns
        # still running and are bridged
        brk = (np.where(np.diff(w) > GAP_GHZ)[0] + 1 if p == "passC_fine"
               else np.array([], dtype=int))
        w = np.insert(w, brk, np.nan); y = np.insert(y, brk, np.nan)
        abl = p == "passA_fine" and "removed" in lab
        ax.plot(w, y, "--" if abl else "-", color=c, lw=1.0 if abl else 1.4,
                zorder=1.5 if abl else 2, label=lab)


def style_axis(ax):
    ax.axhline(1e-2, color="#555555", lw=0.8, ls=":")
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_minor_locator(MultipleLocator(0.01))
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.grid(True, which="minor", axis="x", color="#f0f0f0", lw=0.5)
    ax.set_axisbelow(True)
    ax.text(np.mean(HEAT), 0.04, "ω_p ≈ ω_s/3\ncoupler heating", ha="center",
            va="bottom", transform=ax.get_xaxis_transform(), fontsize=8, color="#555555")
    ax.set_xlabel("pump frequency ω_p (GHz)")
    ax.set_xlim(1.495, 2.005)


def leak_figure(cols, out, prog):
    """Leakage of the three pulses vs w_p; DRAG targets and heating band as in the main figure."""
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.axvspan(*HEAT, color="#999999", alpha=0.18, lw=0)
    plot_series(ax, cols, LEAK_SERIES)
    for w, txt in DRAG_TARGETS:
        ax.axvline(w, color=DRAG_C, lw=0.8, ls=":", alpha=0.6, zorder=1)
        ax.text(w, 0.97, txt.replace(" (DRAG target)", ""), rotation=90, ha="right",
                va="top", transform=ax.get_xaxis_transform(), fontsize=6.5, color=DRAG_C)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.5)
    ax.set_ylabel("leakage out of the computational space")
    style_axis(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0.275, 0.01), fontsize=8.5,
              framealpha=0.92, edgecolor="#cccccc")
    fig.suptitle("Kerr-free coupler, |η| = 2.0, 16 levels: leakage at the calibrated operating "
                 f"point vs ω_p   (updated {time.strftime('%Y-%m-%d %H:%M')})", fontsize=11)
    fig.text(0.5, 0.01, f"finished columns: {prog}\nDotted grey line: 1e-2.  Purple dotted: "
             "A two-pump subharmonics (bare), the DRAG targets.", ha="center", fontsize=8,
             color="#444444")
    fig.subplots_adjust(top=0.92, bottom=0.17, left=0.08, right=0.98)
    fig.savefig(out + ".tmp.png", dpi=130)
    os.replace(out + ".tmp.png", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=R)
    ap.add_argument("--live", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    live = a.live or os.path.join(a.root, "figs", ".live")
    out = a.out or os.path.join(a.root, "figs", "live_infidelity.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cols = load(a.root, live)

    fig, (strip, ax) = plt.subplots(2, 1, figsize=(13, 8.4), sharex=True,
                                    gridspec_kw=dict(height_ratios=[1.25, 3], hspace=0.02))
    strip.set_ylim(0, 1); strip.axis("off")
    ax.axvspan(*HEAT, color="#999999", alpha=0.18, lw=0)
    plot_series(ax, cols, SERIES)
    for eta, c in SWEEP_ETAS.items():
        pts = []
        for f in glob.glob(os.path.join(SWEEP, "s*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if abs(r["eta"] - eta) < 1e-9 and 1.495 <= r["w_p_GHz"] <= 2.005:
                    pts.append((r["w_p_GHz"], r["leak"]))
        if pts:
            a = np.array(sorted(pts))
            ax.plot(a[:, 0], a[:, 1], color=c, lw=0.7, zorder=1,
                    label=f"leakage, uncalibrated |η| = {eta:g} (t_g = {138.89 / eta:.0f} ns)")
    ref = {k[2]: d["infidelity_coherent"] for k, d in cols.items()
           if k[0] == "passA_fine" and d.get("ok") and d.get("infidelity_coherent")}
    if ref:
        wr = np.array(sorted(ref)); draw_labels(strip, ax, spike_labels(wr, np.array([ref[x] for x in wr])))
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.5)
    ax.set_ylabel("coherent infidelity 1 − F")
    style_axis(ax)

    n = {part: sum(1 for k in cols if k[0] == "passA_fine" and k[1] == part) for part in PARTS}
    nc = {part: sum(1 for k in cols if k[0] == "passC_fine" and k[1] == part) for part in PARTS}
    prog = "   ".join((f"{part} C {nc[part]}/{TOTAL_COLS[part]}" if part.endswith("_passC") else
                       f"{part} A {n[part]}/{TOTAL_COLS[part]}"
                       + (f" C {nc[part]}" if part in ("hi", "peaks_hi") else ""))
                      for part in PARTS)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="lower left", bbox_to_anchor=(0.275, 0.01), fontsize=8.5, ncol=1,
              framealpha=0.92, edgecolor="#cccccc")
    fig.suptitle("Kerr-free coupler, |η| = 2.0, 16 levels: calibrated coherent infidelity vs ω_p   "
                 f"(updated {time.strftime('%Y-%m-%d %H:%M')})", y=0.998, fontsize=11)
    fig.text(0.5, 0.008, f"finished columns: {prog}\nTop: spikes of pass A named by the uncalibrated Floquet process within ±5 MHz, one label per process "
             "at its strongest spike; bar = span of its fringes (bold = 1st order, italic = higher order); purple = DRAG targets (bare).\nDotted grey line: 1e-2.  Pass C below 1.75 GHz: lo_passC "
             "(ω_p < 1.69 GHz, outside the heating band) and mid_passC (1.69-1.75 GHz).", ha="center", fontsize=8, color="#444444")
    fig.subplots_adjust(top=0.955, bottom=0.135, left=0.08, right=0.98)
    fig.savefig(out + ".tmp.png", dpi=130)
    os.replace(out + ".tmp.png", out)
    leak_out = os.path.join(os.path.dirname(out), "live_leakage.png")
    leak_figure(cols, leak_out, prog)
    print(f"{time.strftime('%H:%M')} {out}, {leak_out}: {prog}")


if __name__ == "__main__":
    main()
