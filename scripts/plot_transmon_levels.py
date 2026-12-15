"""Transmon-level convergence of the scqubits coupler gate (fixed lambda = 0.1, Kerr-free g4 = 3.54 MHz,
|eta| 2, 16 coupler levels, uncalibrated sin^3).

  plot_transmon_levels.py OUT   (OUT/L<n>/s*of*.jsonl from scripts/leak_sweep_scq_gpu.py)
  -> OUT/figs/transmon_levels.{png,pdf}, OUT/figs/transmon_levels.md

Error of a cutoff L = max_ij |U_L - U_ref|_ij over the 4x4 computational block (dressed basis),
U_ref = the largest L run. Points where the coupler is heated (reference n_c_max > NC_HOT or
leak > LEAK_HOT) are shown but excluded from the summary: there the dynamics are chaotic /
resonant and every truncation differs ([[convergence-skip-heating-points]]).
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
NC_HOT, LEAK_HOT = 1.0, 0.1
W_CROSS = 4.7 - 3.5       # w_p where qubit B (3.5 + w_p) crosses the 4.7 GHz coupler
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e", "#0a2c5c"]   # ordinal blue, light -> dark


def load(d):
    rows = {}
    for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[round(r["w_p_GHz"], 3)] = r
    return rows


R = {int(os.path.basename(d)[1:]): load(d) for d in glob.glob(os.path.join(OUT, "L*"))}
Ls = sorted(L for L in R if R[L])
ref = Ls[-1]
wps = sorted(set.intersection(*(set(R[L]) for L in Ls)))
U = lambda r: np.array(r["U_re"]) + 1j * np.array(r["U_im"])
hot = {w for w in wps if R[ref][w]["n_c_max"] > NC_HOT or R[ref][w]["leak"] > LEAK_HOT}
cool = [w for w in wps if w not in hot]
err = {L: np.array([np.max(np.abs(U(R[L][w]) - U(R[ref][w]))) for w in wps]) for L in Ls[:-1]}
dleak = {L: np.array([abs(R[L][w]["leak"] - R[ref][w]["leak"]) for w in wps]) for L in Ls[:-1]}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig = plt.figure(figsize=(13, 6.4), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1])
a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

for w in hot:                                                  # heated-coupler points: context only
    a.axvspan(w - 0.05, w + 0.05, color="#f2f2f2", lw=0, zorder=0)
for i, L in enumerate(Ls[:-1]):
    a.plot(wps, np.maximum(err[L], 1e-7), color=RAMP[i], lw=2, marker="o", ms=4.5,
           mec="white", mew=1, zorder=3, label=f"{L} levels")
a.axhline(1e-2, color=TEXT2, lw=1, ls="--", zorder=1)
a.text(wps[0], 1.25e-2, "1e-2", color=TEXT2, fontsize=8.5)
a.set_yscale("log")
a.set_ylim(1e-7, 2)
a.set_xlabel("ω_p (GHz)   [qubit B = 3.5 + ω_p]")
a.set_ylabel(f"max |U_L − U_{ref}|  (computational block)")
a.set_title(f"Gate unitary error of each transmon cutoff vs the {ref}-level reference", color=TEXT, loc="left")
a.grid(axis="y", color=GRID, lw=0.8)
a.legend(loc="upper left", ncol=len(Ls) - 1, frameon=False, fontsize=9, bbox_to_anchor=(0, -0.11))
a.axvline(W_CROSS, color=TEXT, lw=1, ls="-.", zorder=2)
a.text(W_CROSS - 0.02, 2e-7, "qubit B below coupler", ha="right", fontsize=8.5, color=TEXT)
a.text(W_CROSS + 0.02, 2e-7, "qubit B above coupler", ha="left", fontsize=8.5, color=TEXT)
a.text(0.995, -0.22, f"grey bands: heated coupler (n_c > {NC_HOT:g} or leak > {LEAK_HOT:g} at {ref} levels), "
       "excluded from the summary", transform=a.transAxes, ha="right", va="top", fontsize=8, color=TEXT2)

ci = [wps.index(w) for w in cool]
lo = [wps.index(w) for w in cool if w < W_CROSS]           # qubit B below the coupler
hi = [wps.index(w) for w in cool if w > W_CROSS]           # qubit B above the coupler
med = [np.median(err[L][ci]) for L in Ls[:-1]]
p90 = [np.percentile(err[L][ci], 90) for L in Ls[:-1]]
mx = [np.max(err[L][ci]) for L in Ls[:-1]]
xs = Ls[:-1]
for idx, col, fill, nm in ((lo, "#1b64be", "#cce3fd", "B below coupler"),
                           (hi, "#eb6f00", "#ffe0c2", "B above coupler")):
    m_ = [np.median(err[L][idx]) for L in xs]
    x_ = [np.max(err[L][idx]) for L in xs]
    b.fill_between(xs, m_, x_, color=fill, lw=0, alpha=0.8)
    b.plot(xs, m_, color=col, lw=2, marker="o", ms=6, mec="white", mew=1,
           label=f"{nm} ({len(idx)} pts): median")
    b.plot(xs, x_, color=col, lw=1.2, ls=":", marker="o", ms=4, label=f"{nm}: max")
b.axhline(1e-2, color=TEXT2, lw=1, ls="--")
b.axvline(5, color=TEXT2, lw=0.8, ls=":")
b.text(5.08, 1.4, "production cutoff", color=TEXT2, fontsize=8.5, va="top")
b.set_yscale("log")
b.set_ylim(1e-7, 2)
b.set_xticks(xs)
b.set_xlabel("transmon levels kept")
b.set_title("Non-heated points", color=TEXT, loc="left")
b.grid(axis="y", color=GRID, lw=0.8)
b.legend(loc="upper left", frameon=False, fontsize=8.5, bbox_to_anchor=(0, -0.11))
fig.suptitle("Is 5 transmon levels enough?  scqubits coupler, fixed λ = 0.1, g4 = 3.54 MHz, |η| = 2, "
             "16 coupler levels, uncalibrated gate", color=TEXT, fontsize=11)
os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, "figs", f"transmon_levels.{ext}"), dpi=150)

lines = [f"# Transmon-level convergence (reference {ref} levels)", "",
         f"{len(wps)} w_p points, {len(hot)} heated (excluded from the summary): "
         + ", ".join(f"{w:.2f}" for w in sorted(hot)), "",
         "| levels | region | pts | median max|dU| | max | median |d leak| | max |d leak| |", "|---|---|---|---|---|---|---|"]
for L in Ls[:-1]:
    for nm, idx in (("B below coupler", lo), ("B above coupler", hi)):
        lines.append(f"| {L} | {nm} | {len(idx)} | {np.median(err[L][idx]):.2e} | {np.max(err[L][idx]):.2e} | "
                     f"{np.median(dleak[L][idx]):.2e} | {np.max(dleak[L][idx]):.2e} |")
lines += ["", "| w_p | " + " | ".join(f"L{L} max|dU|" for L in Ls[:-1]) + f" | leak (L{ref}) | n_c_max (L{ref}) |",
          "|---|" + "---|" * (len(Ls) + 1)]
for j, w in enumerate(wps):
    lines.append(f"| {w:.2f}{' (hot)' if w in hot else ''} | " + " | ".join(f"{err[L][j]:.1e}" for L in Ls[:-1])
                 + f" | {R[ref][w]['leak']:.2e} | {R[ref][w]['n_c_max']:.2f} |")
open(os.path.join(OUT, "figs", "transmon_levels.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:6 + 2 * len(Ls)]))
