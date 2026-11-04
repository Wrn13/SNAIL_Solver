"""The calibrated gates scored at 9 coupler levels vs replayed at 24 (replay_levels.py),
with the 24-level uncalibrated sweep at the same |eta| for reference.

Top: 1 - F_avg of the chirp gate at 9 and 24 levels, its 24-level leakage, and the
uncalibrated 24-level leakage. Bottom: the ratio (1-F at 24) / (1-F at 9) for chirp
and bare -- how much the 9-level calibration under-reads.

Usage:  plot_replay_levels.py REPLAY_DIR CURVES.json SWEEP_DIR OUT_PNG
"""
import glob
import json
import os
import sys

import numpy as np

COL = {"9": "#9aa0a6", "24": "#1baf7a", "leak24": "#1baf7a", "uncal": "#b0279a",
       "bare": "#0b0b0b"}


def main():
    rep, curves, sweep, out = sys.argv[1:5]
    by = {}
    for p in glob.glob(os.path.join(rep, "s*of*.jsonl")):
        for r in map(json.loads, open(p)):
            by.setdefault(round(r["w_p_GHz"], 3), {})[r["variant"]] = r
    c = {round(r["w_p_GHz"], 3): r for r in json.load(open(curves))}
    u = {round(r["w_p_GHz"], 3): r for p in glob.glob(os.path.join(sweep, "s*.jsonl"))
         for r in map(json.loads, open(p))}
    w = np.array(sorted(k for k, v in by.items() if "chirp" in v and "bare" in v))
    f9 = np.array([1 - c[k]["traces"]["chirp+DRAG"]["F_avg"] for k in w])
    f24 = np.array([1 - by[k]["chirp"]["F_avg"] for k in w])
    l24 = np.array([by[k]["chirp"]["leakage"] for k in w])
    b9 = np.array([1 - c[k]["traces"]["bare"]["F_avg"] for k in w])
    b24 = np.array([1 - by[k]["bare"]["F_avg"] for k in w])
    wu = np.array(sorted(k for k in u if w.min() <= k <= w.max()))
    lu = np.array([u[k]["leak"] for k in wu])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.3]})
    ax[0].semilogy(wu, lu, "--", lw=0.8, color=COL["uncal"],
                   label="uncalibrated leakage, 24 lvl")
    ax[0].semilogy(w, f9, "-o", ms=2.5, lw=1, color=COL["9"],
                   label="calibrated chirp 1−F, scored at 9 lvl")
    ax[0].semilogy(w, f24, "-o", ms=2.5, lw=1.2, color=COL["24"],
                   label="same gate replayed at 24 lvl: 1−F")
    ax[0].semilogy(w, l24, ":", lw=1.2, color=COL["leak24"], label="… its leakage")
    ax[0].set_ylabel("1 − F_avg  /  leakage")
    ax[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left",
                 bbox_to_anchor=(0, 1.0))
    ax[1].semilogy(w, f24 / f9, "-o", ms=2.5, lw=1, color=COL["24"], label="chirp")
    ax[1].semilogy(w, b24 / b9, "-o", ms=2.5, lw=0.8, color=COL["bare"], alpha=0.6,
                   label="bare")
    ax[1].axhline(1, color="0.5", lw=0.7, ls=":")
    ax[1].set_ylabel("(1−F at 24 lvl)\n/ (1−F at 9 lvl)")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1].set_xlabel("pump frequency ω_p / 2π (GHz)")
    for a in ax:
        a.xaxis.set_major_locator(MultipleLocator(0.05))
        a.xaxis.set_minor_locator(MultipleLocator(0.01))
        a.grid(True, which="major", color="0.88", lw=0.5)
    fig.suptitle("Calibrated |η|* = 1.3 gates (1 MHz scan, calibrated at 9 coupler levels) "
                 "replayed at 24 levels", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
