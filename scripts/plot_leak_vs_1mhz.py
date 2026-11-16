"""The uncalibrated leakage sweep overlaid with the calibrated 1 MHz wide scan.

Top panel, log axis: the leakage sweep's dressed leakage (leak_sweep.py, uncalibrated,
t_g0(|eta|)) for the |eta| = 1.3 curve (SWEEP13), and the 1 MHz scan's gate error 1 - F
(results/calibrated/drag_curve_1MHz_2026-10-23/figs_fine/table.txt: calibrated at |eta|* = 1.3,
9 levels, w_p = w_a/2 + delta) for the bare and chirp pulses. The two are
different quantities -- leakage of an untuned pulse vs the full error of a tuned one --
so the overlay is for where features line up, not for comparing magnitudes. The scan
flags -250..-207, +1..+17 and +180..+206 MHz as coupler-truncated (caveats.txt).
The Floquet peak labels are drawn as in
plot_leak_sweep.py (the full-band figure keeps only the FULL_TOP leakiest); the coupler
resonance bands are no longer drawn. The leakage axis is fitted to the data (y_floor,
STRIP_FRAC). Also overlaid: the |eta| = 1.3
sweep (SWEEP13) and the calibrated 0.1-0.2 GHz run (CALIB_LOW: 1-F bare/chirp, the
chirp's leakage dotted, its transfer in the bottom panel), zoomed in
leak_vs_calib_lowwp.png. Bottom panel: the sweep's
transfer |<010|U|100>|^2.

Usage:  plot_leak_vs_1mhz.py [SWEEP] [SCAN] [FLOQUET_SUMMARY] [COUPLER_JSON]
Writes SWEEP/figs/leak_vs_1mhz_scan.png (1.5-2.0 GHz) and leak_vs_1mhz_scan_full.png.
"""
import os
import json
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_leak_sweep as P  # noqa: E402

W_A = 3.5
# one hue per family: sweep magenta (|eta| = 1.3), scan black/green, Floquet labels red, coupler bands
# violet (n = 1) / amber (n = 2)
SCAN_STYLE = (("1-F bare", "bare", "#0b0b0b"), ("1-F chirp", "chirp", "#1baf7a"))
SWEEP_STYLE = ((1.3, "#b0279a"),)
# the |eta| = 1.3 sweep and the calibrated low-w_p run (ridge chirp on every column)
SWEEP13 = "results/leak_sweeps/leak_sweep_eta1p3_24lvl_2026-11-02"
CALIB_LOW = "results/calibrated/calib_lowwp_2026-11-02/curves_ridge_all.json"
COUPLER_COLORS = {1: "#6250d6", 2: "#eda100"}
# the full band: no coupler shading, and only the FULL_TOP leakiest resolved Floquet
# labels, kept FULL_SEP GHz apart
FULL_TOP, FULL_SEP = 10, 0.08
# the y axis starts at the decade at or below the lowest plotted value (and spans
# at least YSPAN_MIN decades); the Floquet label strip
# above 1 takes this fraction of the leakage panel
STRIP_FRAC = 0.42
# a label's marker snaps to the sweep's highest point this close to the resonance
ANCHOR_GHZ = 0.002
YSPAN_MIN = 3


def load_scan(scan):
    """(w_p GHz, {column: 1-F}) from table.txt, and the truncation-flagged w_p."""
    rows = []
    for line in open(os.path.join(scan, "figs_fine", "table.txt")):
        f = line.split()
        if len(f) == 9 and re.fullmatch(r"[+-]?\d+", f[0]):
            rows.append([float(x.rstrip("x")) for x in f])
    a = np.array(rows)
    wp = W_A / 2 + a[:, 0] * 1e-3
    cols = {"1-F bare": a[:, 5], "1-F chirp": a[:, 6], "1-F drag": a[:, 7]}
    flagged = []
    for line in open(os.path.join(scan, "figs_fine", "caveats.txt")):
        if "9 levels can represent" in line:
            body = line.split(" at delta = ", 1)[1].split(" MHz")[0]
            flagged = [W_A / 2 + int(x) * 1e-3 for x in body.split(", ")]
    return wp, cols, np.array(flagged)


def load_calib(path):
    """(w_p, {column: 1-F or leakage}) from a curve_drag_vs_bare.py JSON (pass A)."""
    rows = sorted((r for r in json.load(open(path)) if r["ok"]), key=lambda r: r["w_p_GHz"])
    wp = np.array([r["w_p_GHz"] for r in rows])
    tr = lambda k, f: np.array([f(r["traces"][k]) for r in rows])
    return wp, {"1-F bare": tr("bare", lambda t: 1 - t["F_avg"]),
                "1-F chirp": tr("chirp+DRAG", lambda t: 1 - t["F_avg"]),
                "leak chirp": tr("chirp+DRAG", lambda t: t["leakage"]),
                "transfer chirp": tr("chirp+DRAG", lambda t: t["transfer"])}


def spans(xs, step=0.001):
    """Contiguous runs of a sorted pump list, as (lo, hi)."""
    out = []
    for x in np.sort(xs):
        if out and x - out[-1][1] <= 1.5 * step:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def y_floor(series, lo, hi):
    """The decade just below the lowest value any plotted curve reaches in [lo, hi]."""
    v = np.concatenate([y[(x >= lo) & (x <= hi)] for x, y in series])
    v = v[np.isfinite(v) & (v > 0)]
    # at least YSPAN_MIN decades, so the label strip (fixed in data units from
    # P.LABEL_Y) has room for its text
    return 10.0 ** min(-YSPAN_MIN, max(-7, np.floor(np.log10(v.min())))) if v.size else 1e-7


def pick_full(res):
    """The FULL_TOP leakiest resolved resonances (by the |eta| = 1 leak they were
    identified at), kept FULL_SEP apart: plot_leak_sweep's full-band rule."""
    cand = sorted((r for r in res if r["share"] >= P.RES_SHARE_FULL), key=lambda r: -r["leak"])
    out = []
    for r in cand:
        if all(abs(r["w_p_GHz"] - q["w_p_GHz"]) >= FULL_SEP for q in out):
            out.append(r)
        if len(out) >= FULL_TOP:
            break
    return out


def anchor(res, d):
    """Copies of `res` with the marker moved onto the plotted sweep `d`: the highest
    point within ANCHOR_GHZ of the resonance, so the leader line meets the curve."""
    out = []
    for r in res:
        m = np.abs(d["w_p_GHz"] - r["w_p_GHz"]) <= ANCHOR_GHZ
        y = float(d["leak"][m].max()) if m.any() else float(np.interp(r["w_p_GHz"],
                                                                      d["w_p_GHz"], d["leak"]))
        out.append(dict(r, leak=y))
    return out


def figure(data, scan, path, lo, hi, res, coupler, full=False, calib=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    wp_s, cols, flagged = scan
    fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.2]})
    series = [(data[e]["w_p_GHz"], data[e]["leak"]) for e, _ in SWEEP_STYLE if e in data]
    series += [(wp_s, cols[k]) for k, _, _ in SCAN_STYLE]
    if calib is not None:
        series += [(calib[0], calib[1][k]) for k in ("1-F bare", "1-F chirp", "leak chirp")]
    ymin = y_floor(series, lo, hi)
    for e, c in SWEEP_STYLE:
        if e not in data:
            continue
        d = data[e]
        ax[0].semilogy(d["w_p_GHz"], np.clip(d["leak"], 1e-7, 1), lw=0.9, color=c, ls="--",
                       label=f"sweep leakage, |η| = {e:g} (uncalibrated, 24 lvl)")
        ax[1].plot(d["w_p_GHz"], d["transfer"], lw=0.9, color=c, ls="--")
    for key, lab, col in SCAN_STYLE:
        ax[0].semilogy(wp_s, np.clip(cols[key], 1e-7, 1), lw=0.9, color=col, alpha=0.9,
                       label=f"calibrated {lab} 1−F (|η|* = 1.3, 9 lvl)")
    if calib is not None:
        wp_c, cc = calib
        for key, lab, col in SCAN_STYLE:
            ax[0].semilogy(wp_c, np.clip(cc[key], 1e-7, 1), lw=0.9, color=col, alpha=0.9)
        ax[0].semilogy(wp_c, np.clip(cc["leak chirp"], 1e-7, 1), lw=0.9, color=SCAN_STYLE[1][2],
                       ls=":", label="calibrated chirp leakage (0.1–0.2 GHz run)")
        ax[1].plot(wp_c, cc["transfer chirp"], lw=0.9, color=SCAN_STYLE[1][2],
                   label="calibrated chirp")
    if coupler:
        saved = dict(P.COUPLER_COLORS)
        P.COUPLER_COLORS.update(COUPLER_COLORS)
        P.shade_coupler(ax, coupler, lo, hi)
        P.COUPLER_COLORS.clear()
        P.COUPLER_COLORS.update(saved)
    if res:
        # the labels are the |eta| = 1 Floquet identifications; their markers sit on
        # the plotted (|eta| = 1.3) sweep, which carries no Floquet run of its own
        base = data[SWEEP_STYLE[0][0]]
        if full:
            saved = P.RES_TOP_FULL, P.RES_SEP_FULL
            P.RES_TOP_FULL, P.RES_SEP_FULL = FULL_TOP, 0.0
            P.annotate_resonances(ax[0], anchor(pick_full(res), base), None, None)
            P.RES_TOP_FULL, P.RES_SEP_FULL = saved
        else:
            P.annotate_resonances(ax[0], anchor(res, base), lo, hi)
        ax[0].plot([], [], "o", ms=3.5, mfc="none", mec="#c0392b", mew=0.9,
                   label="resonance (Floquet-identified at |η| = 1)")
    for x, lab in P.LANDMARKS_WITH_BANDS if (coupler or full) else P.LANDMARKS:
        if lo <= x <= hi:
            for a in ax:
                a.axvline(x, color="k", lw=0.5, ls=":")
            ax[0].text(x, 1.5 * ymin, " " + lab, fontsize=7, ha="right", va="bottom",
                       rotation=90, color="0.25")
    # the label strip above 1 takes STRIP_FRAC of the panel whatever the data's span
    span = -np.log10(ymin)
    ax[0].set_ylim(ymin, 10.0 ** (span * STRIP_FRAC / (1 - STRIP_FRAC)) if res else 1.5)
    ax[0].set_yticks([10.0 ** e for e in range(int(np.log10(ymin)), 1)])
    ax[0].set_ylabel("leakage (sweep)  /  1 − F (1 MHz scan)")
    ax[0].set_title(f"Uncalibrated leakage sweep vs the calibrated |η|* = 1.3 runs  "
                    f"({lo:g}–{hi:g} GHz)",
                    loc="left", fontsize=10)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.04), fontsize=7.5, ncol=2,
                 frameon=False)
    ax[1].set_ylabel("transfer\n|⟨010|U|100⟩|²")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_xlabel("pump frequency ω_p / 2π (GHz)")
    ax[0].set_xlim(lo, hi)
    major, minor = (0.05, 0.01) if hi - lo <= 0.6 else (0.1, 0.02)
    for a in ax:
        a.xaxis.set_major_locator(MultipleLocator(major))
        a.xaxis.set_minor_locator(MultipleLocator(minor))
        a.grid(True, which="major", axis="x", color="0.85", lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    sweep = sys.argv[1] if len(sys.argv) > 1 else "results/leak_sweeps/leak_sweep_24lvl_2026-10-29"
    scan_dir = sys.argv[2] if len(sys.argv) > 2 else "results/calibrated/drag_curve_1MHz_2026-10-23"
    summ = sys.argv[3] if len(sys.argv) > 3 else "results/floquet/floquet_peaks_2026-10-29/summary.csv"
    cpl = (sys.argv[4] if len(sys.argv) > 4
           else "results/floquet/floquet_wide_2026-10-28/coupler_resonances.json")
    data = P.load(sweep)
    if os.path.isdir(SWEEP13):
        data.update(P.load(SWEEP13))
    calib = load_calib(CALIB_LOW) if os.path.exists(CALIB_LOW) else None
    scan = load_scan(scan_dir)
    res = P.load_resonances(summ) if os.path.exists(summ) else None
    coupler = P.load_coupler_bands(cpl) if os.path.exists(cpl) else None
    figs = os.path.join(sweep, "figs")
    print(figure(data, scan, os.path.join(figs, "leak_vs_1mhz_scan.png"), 1.5, 2.0, res, None))
    if calib is not None:
        print(figure(data, scan, os.path.join(figs, "leak_vs_calib_lowwp.png"), 0.095, 0.205,
                     res, None, calib=calib))
    hi = max(float(d["w_p_GHz"].max()) for d in data.values())
    print(figure(data, scan, os.path.join(figs, "leak_vs_1mhz_scan_full.png"), 0.0, hi, res,
                 None, full=True, calib=calib))


if __name__ == "__main__":
    main()
