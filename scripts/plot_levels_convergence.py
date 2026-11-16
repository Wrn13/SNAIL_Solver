"""Figure for levels_convergence.py: leakage vs coupler levels, per model.

Top row: leakage at each test point vs coupler levels (24 = the existing sweep).
Bottom row: relative error |leak(L) / leak(24) - 1|, with the 10 % and 1 % lines.
One line per test point, coloured by band.

If DIR's runs include levels >= 24 (a test at an eta with no 24-level sweep), the largest
level present is the reference instead, and a min-levels table is printed: per L, the
worst |leak(L) - leak(ref)| / max(leak(ref), 1e-6) and |transfer(L) - transfer(ref)| over the
points (the 1e-6 floor keeps a relative error at leak ~ 1e-10 from deciding the answer).

Usage:  plot_levels_convergence.py [DIR]   (default results/levels/levels_convergence_2026-11-05)
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import levels_convergence as LC  # noqa: E402

TITLES = {"g4=0": "Taylor, g4 = 0", "kerrfree": "Taylor, Kerr-free g4 = 3.54 MHz",
          "exact015": "exact SNAIL, α = 0.15"}
BANDS = [((0.40, 0.50), "0.40–0.50 GHz", "#2a78d6"),
         ((1.19, 1.34), "1.19–1.34 GHz", "#eb6834"),
         ((1.50, 1.75), "1.50–1.75 GHz", "#1baf7a"),
         ((1.565, 1.575), "1.570 GHz resonance", "#e34948"),
         ((1.80, 1.95), "1.80–1.95 GHz", "#6250d6")]


def band_of(w):
    for (lo, hi), lab, col in reversed(BANDS):      # resonance before its parent band
        if lo - 1e-9 <= w <= hi + 1e-9:
            return lab, col
    return "?", "0.5"


def load_ref(pat):
    d = {}
    for f in glob.glob(pat):
        for line in open(f):
            r = json.loads(line)
            if abs(r["eta"] - LC.ETA) < 1e-9 and r.get("levels", 24) == 24:
                d[round(r["w_p_GHz"], 3)] = r
    return d


def table(m, runs, ref, lmax):
    Ls = sorted({n for v in runs.values() for n in v})
    print(f"{m}: reference {lmax} levels, {len(ref)} points")
    print(f"  {'L':>3} {'worst rel leak err':>19} {'at w_p':>7} {'median':>9} "
          f"{'worst |dT|':>11} {'max top_max':>12} {'max n_c':>8}")
    for n in Ls:
        e, dT, top, nc = [], [], [], []
        for w, v in runs.items():
            if n in v and w in ref:
                a, b = v[n], ref[w]
                e.append((abs(a["leak"] - b["leak"]) / max(b["leak"], 1e-6), w))
                dT.append(abs(a["transfer"] - b["transfer"]))
                top.append(a["top_max"])
                nc.append(a["n_c_max"])
        if not e:
            continue
        worst = max(e)
        print(f"  {n:>3} {worst[0]:>19.2e} {worst[1]:>7.3f} {np.median([x for x, _ in e]):>9.1e} "
              f"{max(dT):>11.1e} {max(top):>12.1e} {max(nc):>8.2f}")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/levels/levels_convergence_2026-11-05"
    models = [m for m in LC.MODELS if os.path.exists(os.path.join(out, f"{m}.jsonl"))]
    fig, axes = plt.subplots(2, len(models), figsize=(5.2 * len(models), 7.6),
                             sharex=True, squeeze=False)
    seen = set()
    for c, m in enumerate(models):
        runs = {}
        for line in open(os.path.join(out, f"{m}.jsonl")):
            r = json.loads(line)
            runs.setdefault(round(r["w_p_GHz"], 3), {})[r["levels"]] = r
        eta = r["eta"]
        lmax = max(n for v in runs.values() for n in v)
        if lmax >= 24:                                   # self-contained reference
            ref = {}
            for w, v in runs.items():
                if lmax in v:
                    ref[w] = v.pop(lmax)
            table(m, runs, ref, lmax)
        else:
            ref, lmax = load_ref(LC.REFS[m]), 24
        for w in sorted(runs):
            pts = dict(runs[w])
            if w in ref:
                pts[lmax] = ref[w]
            L = np.array(sorted(pts))
            le = np.array([pts[n]["leak"] for n in L])
            lab, col = band_of(w)
            kw = dict(color=col, lw=1.5, marker="o", ms=4)
            axes[0, c].semilogy(L, np.maximum(le, 1e-12), label=lab if lab not in seen else None,
                                **kw)
            seen.add(lab)
            if lmax in pts:
                rel = np.abs(le[:-1] / max(le[-1], 1e-15) - 1)
                axes[1, c].semilogy(L[:-1], np.maximum(rel, 1e-6), **kw)
        axes[0, c].set_title(f"{TITLES[m]}, |η| = {eta:g}", fontsize=11)
        for y, ls in ((0.1, "--"), (0.01, ":")):
            axes[1, c].axhline(y, color="0.4", ls=ls, lw=1)
        axes[1, c].text(6.2, 0.12, "10 %", fontsize=8, color="0.3")
        axes[1, c].text(6.2, 0.012, "1 %", fontsize=8, color="0.3")
        axes[1, c].set_xlabel("coupler levels", fontsize=10)
        for ax in axes[:, c]:
            ax.grid(True, color="0.9", lw=0.6)
            ax.set_xticks(sorted({n for v in runs.values() for n in v} | {lmax}))
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("leakage (uncalibrated)", fontsize=10)
    axes[1, 0].set_ylabel(f"|leak(L) / leak({lmax}) − 1|", fontsize=10)
    fig.legend(loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    path = os.path.join(out, "figs", "levels_convergence.png")
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    main()
