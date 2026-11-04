"""Floquet branch plots for the leakage-sweep peaks (floquet_peaks.py follow-up).

floquet_peaks.py kept only the diabatic beats; this re-tracks the whole spectrum for the
peaks whose leakage exceeds LEAK_MIN and draws each one in the style of
docs/floquet-analysis/floquet_branches_d<delta>.png: every labelled branch relative to
the input's own branch (black), folded into one zone, coloured and thickened by its
weight on the leading partner state that floquet_peaks.py found in the pulse replay.
Only branches that somewhere in the window hold more than WEIGHT_MIN of it (on at
least MIN_POINTS drive points) are drawn, and those are drawn whole (the 24-level
spectrum is too dense to read otherwise).
For a |100> or |010> input the reference is the swap doublet's mean (both its branches
black, as in the docs figures). The window is 2.5x the larger of the partner's beat at
zero drive and at the pulse peak, clipped to 20..300 MHz and to the zone w_p/2.
Every significant branch is labelled by its zero-drive Fock state (the tracking
follows it adiabatically, so past a broad avoided crossing the name is where it came
from, not what it holds). Significant means a branch in the window that, somewhere in
the window, holds > SIG_WEIGHT on the leading partner on at least MIN_POINTS drive
points (i.e. is visibly drawn); the MAX_LABELS heaviest are named at their closest
drawn approach to the reference (where a crossing would be).

Same device, levels (24), drive grid (0 .. 1.05 |eta|_pk, 81 points) and steps per period
(500) as floquet_peaks.py, read from its results.

Usage:  floquet_peak_branches.py run  OUT PEAKS_DIR [--leak-min 0.1] [--shard i/n] [--workers N]
        floquet_peak_branches.py plot OUT PEAKS_DIR [--leak-min 0.1]
Results: OUT/npz/w<w_p MHz>_e<eta>.npz, OUT/figs/branches_w<w_p MHz>_e<eta>.png and
OUT/figs/branches_all.png (every peak on one sheet).
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leak_sweep as L  # noqa: E402

LEAK_MIN = 0.1
WEIGHT_MIN = 0.1
SIG_WEIGHT = WEIGHT_MIN
MAX_LABELS = 8
MIN_POINTS = 3                       # drawn on at least this many drive points
MAX_LABELS_SMALL = 4


def peaks(peaks_dir, leak_min):
    """floquet_peaks.py results with sweep leakage above `leak_min`, joined to it."""
    import csv
    leak = {(round(float(r["w_p_GHz"]), 6), float(r["eta"])): float(r["leak"])
            for r in csv.DictReader(open(os.path.join(peaks_dir, "peaks.csv")))}
    rows = [json.loads(line) for p in sorted(glob.glob(os.path.join(peaks_dir, "s*.jsonl")))
            for line in open(p)]
    out = []
    for r in rows:
        r["leak"] = leak[(round(r["w_p_GHz"], 6), r["eta"])]
        if r["leak"] > leak_min:
            out.append(r)
    return sorted(out, key=lambda r: (r["eta"], r["w_p_GHz"]))


def path_for(out, r):
    return os.path.join(out, "npz", f"w{1e3 * r['w_p_GHz']:.0f}_e{r['eta']:g}.npz")


def run(job):
    from snail_solver import floquet as F
    from snail_solver.device_utils import build_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    r, path = job
    dev, branch = L.device()
    cfg = config_at_wp(dev, r["w_p_GHz"], branch=branch, levels=r["levels"])
    cpl, w_p, _pk = build_coupler(cfg, r["t_g_ns"], 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    m = F.model_from_coupler(cpl, w_p)
    states = [r["input"]] + [p["partner"] for p in r["processes"]]
    occ = [tuple(int(c) for c in s) for s in states]
    tr = F.track(m, r["eta_grid"], n_steps=r["steps"], weights_on=occ)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, w_p_GHz=tr["w_p_GHz"], eta=tr["eta"], labels=np.array(tr["labels"]),
                        eps_GHz=tr["eps_GHz"], states=np.array(states),
                        weights=np.stack([tr["weights"][s] for s in states]).astype(np.float32),
                        step_overlap=tr["step_overlap"].astype(np.float32))
    os.replace(tmp, path)
    return path


def window_for(r, hi=300.0):
    p = r["processes"][0]
    return float(np.clip(2.5 * max(abs(p["Delta0_MHz"]), abs(p["Delta_pk_MHz"])), 20.0, hi))


def ket(s):
    """Fock key -> ket text; the coupler index may run past 9 (24 levels: "0010")."""
    s = str(s)
    return rf"$|{s}\rangle$" if len(s) == 3 else rf"$|{s[0]}{s[1]},{s[2:]}\rangle$"


def _declutter(ys, gap, lo, hi):
    """Label heights pushed apart to at least `gap`, in order, kept inside [lo, hi]."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    shift = max(0.0, out[order[-1]] - hi) if len(ys) else 0.0
    out -= shift
    for a, b in zip(order[::-1][:-1], order[::-1][1:]):
        out[b] = min(out[b], out[a] - gap)
    return np.clip(out, lo, hi)


def label_branches(ax, eta, rel, Wall, comp, win, lab, small):
    """Name the significant branches (see module notes); returns their indices."""
    from plot_floquet_tracking import INK
    import matplotlib.patheffects as pe
    w = np.where((np.abs(rel) < win)[None], Wall, 0.0).max(axis=0)   # (n, dim)
    drawn = w > SIG_WEIGHT                                           # where it is drawn
    peak = w.max(axis=0)
    cand = [m for m in np.argsort(peak)[::-1]
            if m not in comp and drawn[:, m].sum() >= MIN_POINTS]
    cand = cand[:MAX_LABELS_SMALL if small else MAX_LABELS]
    if not cand:
        return []
    at = [int(np.argmin(np.where(drawn[:, m], np.abs(rel[:, m]), np.inf))) for m in cand]
    x = np.array([eta[i] for i in at])
    y0 = np.array([rel[i, m] for i, m in zip(at, cand)])
    y = _declutter(y0, 0.09 * win, -0.95 * win, 0.95 * win)
    fs = 4.6 if small else 6.2
    for m, xi, yi, yt in zip(cand, x, y0, y):
        ax.plot([xi], [yi], "o", ms=1.6 if small else 2.2, color=INK, zorder=7)
        ha = "left" if xi < 0.8 * eta[-1] else "right"
        dx = (0.015 if ha == "left" else -0.015) * eta[-1]
        if abs(yt - yi) > 1e-9:
            ax.plot([xi, xi + dx], [yi, yt], color=INK, lw=0.4, zorder=7)
        ax.text(xi + dx, yt, ket(lab[m]), fontsize=fs, ha=ha, va="center", color=INK,
                zorder=8, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    return cand


def panel(ax, d, r, cbar=True, small=False):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from plot_floquet_tracking import INK, INK2, WEIGHT_CMAP, clean
    lab = list(d["labels"])
    eta = d["eta"]
    E = d["eps_GHz"] * 1e3
    zone = float(d["w_p_GHz"]) * 1e3
    p = r["processes"][0]
    if r["input"] in ("100", "010"):
        i1, i2 = lab.index("100"), lab.index("010")
        ref = 0.5 * (E[:, i1] + E[:, i2] - zone * np.round((E[:, i2] - E[:, i1]) / zone))
        comp, ref_lab = [i1, i2], r"$|100\rangle,|010\rangle$ doublet"
    else:
        ref = E[:, lab.index(r["input"])]
        comp, ref_lab = [lab.index(r["input"])], rf"$|{r['input']}\rangle$ branch"
    W = d["weights"][list(d["states"]).index(p["partner"])]          # (n, dim)
    rel = (E - ref[:, None] + zone / 2) % zone - zone / 2
    win = min(window_for(r), zone / 2)
    heavy = ((np.abs(rel) < win) & (W > WEIGHT_MIN)).sum(axis=0) >= MIN_POINTS
    segs, cols = [np.zeros((0, 2, 2))], [np.zeros(0)]
    for m in range(rel.shape[1]):
        y = rel[:, m]
        if m in comp or not heavy[m]:
            continue
        pts = np.column_stack([eta, y])
        s = np.stack([pts[:-1], pts[1:]], axis=1)
        wm = 0.5 * (W[:-1, m] + W[1:, m])
        ok = np.abs(np.diff(y)) < zone / 4                           # no fold jumps
        segs.append(s[ok])
        cols.append(wm[ok])
    segs, cols = np.concatenate(segs), np.concatenate(cols)
    o = np.argsort(cols)                                              # heavy on top
    lw0, lw1 = (0.25, 1.2) if small else (0.4, 1.6)
    lc = LineCollection(segs[o], cmap=WEIGHT_CMAP, norm=plt.Normalize(0, 0.5),
                        linewidths=lw0 + lw1 * np.clip(cols[o] / 0.5, 0, 1))
    lc.set_array(cols[o])
    ax.add_collection(lc)
    for m in comp:
        y = rel[:, m]
        y = np.where(np.abs(np.diff(y, prepend=y[0])) > zone / 4, np.nan, y)
        ax.plot(eta, y, color=INK, lw=1.0 if small else 1.3, zorder=5)
    label_branches(ax, eta, rel, W[None], comp, win, lab, small)
    ax.axvline(r["eta_peak"], color=INK2, lw=0.5, ls=":")
    ax.set_xlim(0, eta[-1])
    ax.set_ylim(-win, win)
    k = p["k"]
    title = (rf"$\omega_p/2\pi={r['w_p_GHz']:.3f}$ GHz, leak {r['leak']:.2f}: "
             rf"$|{r['input']}\rangle\to|{p['partner']}\rangle$ ({p['share']:.0%}), "
             f"{k} photon{'s' if abs(k) != 1 else ''}")
    if small:
        title = (f"{r['w_p_GHz']:.3f} GHz, leak {r['leak']:.2f}\n"
                 rf"$|{r['input']}\rangle\to|{p['partner']}\rangle$ ({p['share']:.0%}), k = {k}")
    ax.set_title(title, fontsize=5.6 if small else 7.2)
    if not small:
        ax.set_xlabel(r"Constant pump $|\eta|$")
        ax.set_ylabel("Quasienergy $-$ reference (MHz)")
        ax.text(0.02, 0.97, f"black: {ref_lab}\nlabels: zero-drive state",
                transform=ax.transAxes, fontsize=6.5, va="top", color=INK)
    else:
        ax.tick_params(labelsize=5, length=2)
    if cbar:
        cb = ax.figure.colorbar(lc, ax=ax, pad=0.02, shrink=0.9)
        cb.set_label(rf"branch weight on $|{p['partner']}\rangle$")
        cb.outline.set_visible(False)
    clean(ax)
    return lc


def plot(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_floquet_tracking import style
    style()
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    have = [(r, np.load(path_for(out, r))) for r in rows if os.path.exists(path_for(out, r))]
    for r, d in have:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        panel(ax, d, r)
        stem = os.path.join(figs, os.path.basename(path_for(out, r))[:-4].replace("w", "branches_w", 1))
        fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    nc = 6
    nr = int(np.ceil(len(have) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.5 * nr), squeeze=False)
    fig.subplots_adjust(hspace=0.6, wspace=0.3)
    for ax, (r, d) in zip(axes.ravel(), have):
        lc = panel(ax, d, r, cbar=False, small=True)
    for ax in axes.ravel()[len(have):]:
        ax.axis("off")
    fig.supxlabel(r"Constant pump $|\eta|$ (dotted: pulse peak)")
    fig.supylabel("Quasienergy − input branch / doublet (MHz); window per panel")
    cb = fig.colorbar(lc, ax=axes, shrink=0.3, pad=0.01)
    cb.set_label("branch weight on the leading partner")
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(figs, "branches_all.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"{len(have)}/{len(rows)} peaks plotted -> {figs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "plot"))
    ap.add_argument("out")
    ap.add_argument("peaks_dir")
    ap.add_argument("--leak-min", type=float, default=LEAK_MIN)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rows = peaks(a.peaks_dir, a.leak_min)
    if a.mode == "plot":
        plot(a.out, rows)
        return
    i, n = (int(x) for x in a.shard.split("/"))
    todo = [r for r in rows[i::n] if not os.path.exists(path_for(a.out, r))]
    print(f"shard {i}/{n}: {len(rows[i::n])} peaks, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, (r, path_for(a.out, r))): r for r in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            r = futs[fu]
            try:
                print(f"[{k}/{len(todo)}] {fu.result()}", flush=True)
            except Exception as e:                       # keep going; log and skip
                print(f"[{k}/{len(todo)}] w_p={r['w_p_GHz']:.3f} eta={r['eta']} FAILED: {e!r}",
                      flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    main()
