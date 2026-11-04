"""Coherent infidelity with chirp vs without, from one pass-A curves JSON.

Pass A (--max-drag-channels 0) stores two traces per calibrated column: "bare" and
"chirp+DRAG", which with no DRAG channels is the chirp-only pulse. Top panel: 1 - F_avg
of both against w_p (log); bottom: the chirp gain (1-F bare)/(1-F chirp). Columns
that failed calibration are marked along the bottom of the top panel, and columns that
played no chirp (chirp_excluded, or chirp_free: no measurable shift) are drawn hollow on the chirp curve.

Usage:  plot_chirp_vs_bare.py CURVES_JSON OUT_PNG
"""
import json
import sys

import numpy as np

BARE, CHIRP = "#0b0b0b", "#1baf7a"


def load(path):
    rows = sorted(json.load(open(path)), key=lambda r: r["w_p_GHz"])
    ok, bad = [], []
    for r in rows:
        tr = r.get("traces") or {}
        b, c = tr.get("bare"), tr.get("chirp+DRAG")
        if r["ok"] and b and c:
            ok.append((r["w_p_GHz"], 1 - b["F_avg"], 1 - c["F_avg"], b["t_g_ns"],
                       bool(r.get("chirp_excluded") or r.get("chirp_free"))))
        else:
            bad.append((r["w_p_GHz"], (r.get("error") or {}).get("stage") or "refused"))
    return np.array(ok, dtype=float), bad


def main():
    src, out = sys.argv[1], sys.argv[2]
    a, bad = load(src)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    wp, eb, ec, tg, excl = a.T if a.size else (np.array([]),) * 5
    excl = excl.astype(bool)
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.3]})
    ax[0].semilogy(wp, eb, "-o", ms=2.5, lw=1, color=BARE, label="bare (no chirp)")
    ax[0].semilogy(wp, ec, "-o", ms=2.5, lw=1, color=CHIRP, label="chirp")
    if excl.any():
        ax[0].semilogy(wp[excl], ec[excl], "o", ms=5, mfc="white", mec=CHIRP,
                       label=f"no shift measured, chirp = 0 ({excl.sum()})")
    lo = min(eb.min(), ec.min()) if wp.size else 1e-4
    if bad:
        ax[0].plot([w for w, _ in bad], [lo / 2] * len(bad), "x", color="#e34948", ms=5,
                   label=f"calibration failed ({len(bad)})")
    ax[0].set_ylabel("coherent infidelity  1 − F_avg")
    ax[0].legend(frameon=False, fontsize=8.5, ncol=4, loc="lower left",
                 bbox_to_anchor=(0, 1.0))
    gain = eb / ec
    ax[1].semilogy(wp, gain, "-o", ms=2.5, lw=1, color=CHIRP)
    ax[1].axhline(1, color="0.5", lw=0.7, ls=":")
    ax[1].set_ylabel("chirp gain\n(1−F bare)/(1−F chirp)")
    ax[1].set_xlabel("pump frequency ω_p / 2π (GHz)")
    for x in ax:
        x.xaxis.set_major_locator(MultipleLocator(0.01))
        x.xaxis.set_minor_locator(MultipleLocator(0.002))
        x.grid(True, which="major", color="0.88", lw=0.5)
    eta = json.load(open(src))[0]["target_eta"]
    fig.suptitle(f"Calibrated gate, chirp vs no chirp  (|η|* = {eta:g}, 9 coupler levels, "
                 f"median t_g = {np.median(tg):.0f} ns)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"{len(wp)} calibrated, {len(bad)} failed -> {out}")
    if wp.size:
        print(f"median 1-F bare {np.median(eb):.3e}, chirp {np.median(ec):.3e}; "
              f"best chirp {ec.min():.3e} at {wp[np.argmin(ec)]:.3f} GHz; "
              f"chirp better at {np.mean(gain > 1):.0%} of columns")


if __name__ == "__main__":
    main()
