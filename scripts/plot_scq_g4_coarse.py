"""Coarse (10 MHz) g4 x w_p maps of the scqubits-coupler sweep, next to the TQ run on the same cells.

  plot_scq_g4_coarse.py SCQ_OUT [TQ_OUT[,TQ_OUT2...]]  ->  SCQ_OUT/figs/scq_coarse_map.{png,pdf}, scq_coarse_summary.md

Panels: (top) lambda_b and t_g vs w_p of the scqubits run (fixed g: lambda follows qubit B);
(middle) scqubits leakage; (bottom) TQ leakage (fixed lambda = 0.1) on the same w_p cells.
Cells are drawn at their own 10 MHz / 0.1 MHz size, so the coarse grid shows as a filled map.
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

scq = sys.argv[1]
tq = sys.argv[2] if len(sys.argv) > 2 else "results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12"
g4v = lambda d: float(d.rsplit("_", 1)[1].replace("p", "."))


def load(out, keep=None):
    rows = {}
    for d in glob.glob(os.path.join(out, "g4_*")):
        g = round(g4v(d), 2)
        for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                w = round(r["w_p_GHz"], 3)
                if keep is None or (g, w) in keep:
                    rows[(g, w)] = r
    return rows


S = load(scq)
T = {}
for _d in tq.split(","):       # several TQ folders (e.g. the original + the 2.0-2.5 GHz extension)
    T.update(load(_d))
g4s = sorted({g for g, _ in S})
wps = np.round(np.arange(0.06, 2.5 + 1e-9, 0.01), 3)
gi = {g: i for i, g in enumerate(g4s)}
wi = {w: i for i, w in enumerate(wps)}


def grid(rows, key):
    Z = np.full((len(g4s), len(wps)), np.nan)
    for (g, w), r in rows.items():
        if g in gi and w in wi:
            Z[gi[g], wi[w]] = r[key]
    return Z


def edges(c):
    c = np.asarray(c, float)
    m = 0.5 * (c[1:] + c[:-1])
    return np.r_[c[0] - (m[0] - c[0]), m, c[-1] + (c[-1] - m[-1])]


Ls, Lt = grid(S, "leak"), grid(T, "leak")
X, Y = edges(wps), edges(g4s)
ref = {w: S[(3.54, w)] for w in wps if (3.54, w) in S}
mode = next(iter(S.values())).get("coupling", "fixed_g")
mlabel = "fixed λ = 0.1 (g solved per point)" if mode == "lambda" else "fixed g (λ follows qubit B)"

fig, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True,
                       gridspec_kw={"height_ratios": [1, 2.4, 2.4]}, constrained_layout=True)
w_r = sorted(ref)
_ins = [i for i in range(1, len(w_r)) if w_r[i] - w_r[i - 1] > 0.015]   # break lines over skipped w_p
for i in reversed(_ins):
    w_r.insert(i, None)
_wk = list(w_r)
_y = lambda key: [np.nan if w is None else ref[w][key] for w in _wk]
w_r = [np.nan if w is None else w for w in _wk]
a0 = ax[0]
a0.plot(w_r, _y("lam_b"), color="#2a6fdb", lw=1.6, label=f"λ_b (scqubits, {mode})")
a0.plot(w_r, _y("lam_a"), color="#2a6fdb", lw=1.0, ls=":", label="λ_a")
a0.axhline(0.1, color="0.5", lw=0.8, ls="--", label="λ = 0.1 (TQ run)")
a0.set_ylabel("λ")
a0.set_ylim(0, 0.7)
a1 = a0.twinx()
a1.plot(w_r, _y("t_g_ns"), color="#d9480f", lw=1.4, label="t_g (scqubits)")
a1.axhline(69.44, color="#d9480f", lw=0.8, ls="--", label="t_g = 69.4 ns (TQ run)")
a1.set_ylabel("t_g (ns)")
h0, l0 = a0.get_legend_handles_labels()
h1, l1 = a1.get_legend_handles_labels()
a0.legend(h0 + h1, l0 + l1, loc="upper right", ncol=3, fontsize=8, frameon=False)
a0.set_title("Coupling and gate length along the sweep (g4 = 3.54 MHz; g4 changes them very little)", fontsize=10)

norm = LogNorm(1e-4, 1)
for a, Z, name in ((ax[1], Ls, f"scqubits transmons, {mlabel}, 5 transmon levels"),
                   (ax[2], Lt, "transmon quartic (TQ), fixed λ = 0.1, 3 transmon levels")):
    a.set_facecolor("0.88")
    m = a.pcolormesh(X, Y, np.ma.masked_invalid(np.maximum(Z, 1e-6)), norm=norm, cmap="magma_r", shading="flat")
    a.axhline(3.54, color="#2a6fdb", lw=0.9, ls="--")
    a.set_ylabel("g4 (MHz)")
    a.set_title(name, fontsize=10)
ax[2].set_xlabel("ω_p (GHz)   [qubit B = 3.5 + ω_p]")
ax[2].set_xlim(X[0], X[-1])
cb = fig.colorbar(m, ax=ax[1:], shrink=0.9)
cb.set_label("leakage (uncalibrated gate)")
fig.suptitle("Uncalibrated-gate leakage, |η| = 2, 16 coupler levels, 10 MHz × 0.1 MHz cells "
             "(grey: not run / not identifiable)", fontsize=11)
os.makedirs(os.path.join(scq, "figs"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(scq, "figs", f"scq_coarse_map.{ext}"), dpi=150)

common = [k for k in S if k in T]
good = lambda R, ks: sum(R[k]["leak"] < 1e-2 for k in ks)
lines = ["# scqubits g4 coarse map vs TQ", "",
         f"scqubits points: {len(S)}; common with TQ (w_p <= 2.0): {len(common)}", "",
         f"leak < 1e-2 on common points: scqubits {good(S, common)}, TQ {good(T, common)}",
         f"leak < 1e-2, scqubits, all points: {good(S, list(S))} of {len(S)}", "",
         *(["Caveat: TQ holds lambda = 0.1 (t_g 69.4 ns); scqubits holds g fixed, so lambda_b and t_g vary with",
           "qubit B (top panel). The difference mixes the model change and the coupling convention;",
           "SCQ_COUPLING=lambda isolates the model change.", ""] if mode != "lambda" else
          ["Coupling: lambda = 0.1 held (g solved per point), the same convention as TQ.", ""]),
         "| g4 (MHz) | scq good | TQ good (common) | common |", "|---|---|---|---|"]
for g in g4s:
    ks = [k for k in common if k[0] == g]
    lines.append(f"| {g:.2f} | {sum(S[k]['leak'] < 1e-2 for k in S if k[0] == g)} | {good(T, ks)} | {len(ks)} |")
open(os.path.join(scq, "figs", "scq_coarse_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:7]))
