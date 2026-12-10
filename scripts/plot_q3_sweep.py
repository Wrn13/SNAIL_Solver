"""Plots and summary of the three-qubit sweep (scripts/q3_sweep.sh, leak_sweep_3q_gpu.py rows).

Reads OUT/gate13, OUT/gate23_above, OUT/gate23_below and writes, against the swept qubit q3:
  figs/q3_gates.png   leakage, transfer and spectator excitation of the 13 and 23 gates
  summary.md          per gate: points, good points (leak < 1e-2, 1e-3), best q3, and the q3 at which
                      BOTH gates have leak < 1e-2 (a q3 where both partners can be iSWAPped)

    plot_q3_sweep.py OUT
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLOOR = 1e-6


def load(d):
    rows = {}
    for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                rows[round(r["w3_GHz"], 3)] = r
    w = np.array(sorted(rows))
    get = lambda k: np.array([rows[x][k] for x in w])
    if not len(w):
        return None
    return dict(w3=w, leak=get("leak"), transfer=get("transfer"), top=get("top_max"),
                spec=np.array([max(rows[x]["spec_exc"]) for x in w]),
                cpl=np.array([max(rows[x]["leak_cpl"]) for x in w]))


def merge(*parts):
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(out["w3"])
    return {k: v[o] for k, v in out.items()}


def main():
    out = sys.argv[1]
    g13 = load(os.path.join(out, "gate13"))
    g23 = merge(load(os.path.join(out, "gate23_below")), load(os.path.join(out, "gate23_above")))
    gates = {"13 (q1 = 3.5 with q3; q2 = 3.8 spectator)": g13,
             "23 (q2 = 3.8 with q3; q1 = 3.5 spectator)": g23}
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for (name, d), c in zip(gates.items(), ("C0", "C3")):
        if d is None:
            continue
        axes[0].semilogy(d["w3"], np.clip(d["leak"], FLOOR, None), color=c, lw=0.8, label=f"gate {name}")
        axes[1].plot(d["w3"], d["transfer"], color=c, lw=0.8)
        axes[2].semilogy(d["w3"], np.clip(d["spec"], FLOOR, None), color=c, lw=0.8,
                         label=f"gate {name[:2]}: leak with spectator excited")
        axes[2].semilogy(d["w3"], np.clip(d["cpl"], FLOOR, None), color=c, lw=0.6, ls=":",
                         label=f"gate {name[:2]}: leak with spectator in |0>")
    for ax in axes:
        for q, lab in ((3.5, "q1"), (3.8, "q2"), (4.7, "coupler")):
            ax.axvline(q, color="0.6", lw=0.6, ls="--")
        ax.grid(alpha=0.3)
    axes[0].axhline(1e-2, color="k", lw=0.5, ls=":")
    axes[0].set_ylabel("leakage (uncalibrated)"); axes[0].legend(fontsize=8)
    axes[0].set_ylim(FLOOR, 1.5)
    axes[1].set_ylabel("transfer |<b|U|a>|^2"); axes[1].set_ylim(0, 1.02)
    axes[2].set_ylabel("max over inputs"); axes[2].legend(fontsize=7, ncol=2)
    axes[2].set_ylim(FLOOR, 1.5); axes[2].set_xlabel("q3 frequency (GHz)")
    fig.suptitle("Three-qubit sweep: q1 = 3.5, q2 = 3.8 GHz, q3 swept; Kerr-free TQ device, "
                 "|eta| 2.0, 16 coupler levels, uncalibrated sin^3")
    fig.tight_layout()
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    fig.savefig(os.path.join(out, "figs", "q3_gates.png"), dpi=140)

    # A point counts as a GOOD gate only if it also swaps: low leakage with transfer ~0 is a gate
    # that does nothing (2026-12-02: the old table ranked q3 by leakage alone and its "best"
    # rows, q3 4.50-4.57, had transfer < 0.04).
    TMIN = 0.9
    S = ["# Three-qubit sweep summary\n",
         f"good = leak < 1e-2 AND transfer > {TMIN} (uncalibrated pulse, so transfer is far from 1 "
         "at most points)\n",
         "| gate | points | leak < 1e-2 | good | best good q3 (leak, transfer) |",
         "|---|---|---|---|---|"]
    for name, d in gates.items():
        if d is None:
            continue
        ok = (d["leak"] < 1e-2) & (d["transfer"] > TMIN)
        best = "-"
        if ok.any():
            k = int(np.argmin(np.where(ok, d["leak"], np.inf)))
            best = f"{d['w3'][k]:.3f} ({d['leak'][k]:.1e}, {d['transfer'][k]:.3f})"
        S.append(f"| {name} | {len(d['w3'])} | {int(np.sum(d['leak'] < 1e-2))} | {int(ok.sum())} | {best} |")
    if g13 is not None and g23 is not None:
        common = np.intersect1d(g13["w3"], g23["w3"])
        l13 = dict(zip(g13["w3"], g13["leak"]))
        l23 = dict(zip(g23["w3"], g23["leak"]))
        t13 = dict(zip(g13["w3"], g13["transfer"]))
        t23 = dict(zip(g23["w3"], g23["transfer"]))
        good = lambda w: l13[w] < 1e-2 and l23[w] < 1e-2 and t13[w] > TMIN and t23[w] > TMIN
        both = [w for w in common if good(w)]
        S.append(f"\nq3 values where BOTH gates are good: {len(both)} of {len(common)}")
        # closest to good for both: the worse of the two gates, scored by infidelity-like
        # max(leak, 1 - transfer)
        score = lambda w: max(l13[w], l23[w], 1 - t13[w], 1 - t23[w])
        best = sorted(common, key=score)[:10]
        S.append("\nq3 closest to a good gate for both (sorted by the worst of leak and 1 - transfer):\n")
        S.append("| q3 (GHz) | leak 13 | transfer 13 | leak 23 | transfer 23 |")
        S.append("|---|---|---|---|---|")
        for w in best:
            S.append(f"| {w:.3f} | {l13[w]:.2e} | {t13[w]:.3f} | {l23[w]:.2e} | {t23[w]:.3f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))


if __name__ == "__main__":
    main()
