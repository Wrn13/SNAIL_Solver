"""Does the 3-level-transmon Floquet map miss anything? 3 vs 10 transmon levels.

Compares the stored 3-level map (FLOQUET_DIR/levels<L>, 3 x 3 x L) with the
`floquet_branch_map_gpu.py` map at more transmon levels (FLOQUET_DIR/q<Q>_levels<L>),
same coupler truncation, same |eta| grid and tracking, on the common detunings:

  1. the resonance drive eta_meet of every process in `floquet_branch_map.PROCESSES`
     (as `analyze_floquet_map.py` defines it), 3 vs Q levels
  2. the computational branches' (|000>, |100>, |010>, |110>) population on states
     with a transmon in |3> or above -- leak partners the 3-level map cannot hold --
     max over |eta| <= the scan's peak drive, and the largest single such partner
  3. the iSWAP doublet splitting eps_010 - eps_100 - w_p (the gate's exchange rate,
     sets the calibrated amplitude), 3 vs Q levels

Usage:  compare_floquet_transmon_levels.py FLOQUET_DIR [Q] [L] [OUT_STEM]
Writes OUT_STEM.{txt,png,pdf} (default FLOQUET_DIR/q<Q>_levels<L>/compare_q3).
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_floquet_map as A  # noqa: E402
import floquet_branch_map as M  # noqa: E402

ETA_PEAK = 1.3           # the scan's calibrated peak drive
HIGH_MIN = 1e-2          # partner weight worth naming
SPIKES = (1.510, 1.580, 1.680, 1.950)
COLS = ("000", "100", "010", "110")


def occ(label):
    return int(label[0]), int(label[1]), int(label[2:])


def maps(d):
    return {float(os.path.basename(p)[1:-4]): p for p in glob.glob(os.path.join(d, "d*.npz"))}


def splitting(tr):
    L = tr["labels"]
    E = tr["eps_GHz"]
    z = tr["w_p_GHz"]
    r = E[:, L.index("010")] - E[:, L.index("100")] - z
    return (r - z * np.round(r / z)) * 1e3            # MHz, nearest zone


MANIFOLD = {"000": ("000",), "100": ("100", "010"), "010": ("100", "010"), "110": ("110",)}
BREAK_MIN = 0.5
SUSTAIN = 3              # grid points (~0.02 in |eta|): narrower crossings are passed
                         # diabatically by a pulse and do not count as a breakdown


def first_sustained(mask):
    """Index of the first run of >= SUSTAIN consecutive True, or None."""
    run = 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        if run >= SUSTAIN:
            return i - SUSTAIN + 1
    return None


def break_eta(tr, k):
    """First |eta| where branch `k` keeps < BREAK_MIN of its population in its
    computational manifold (|000>; the |100>/|010> doublet; |110>), from the watched
    weights -- the same measure at any truncation. It must stay below for SUSTAIN
    consecutive points."""
    L = tr["labels"]
    w = sum(np.asarray(tr["weights"][s])[:, L.index(k)] for s in MANIFOLD[k])
    i = first_sustained(w < BREAK_MIN)
    return np.nan if i is None else float(tr["eta"][i])


def onset(eta, w, level):
    i = first_sustained(w > level)
    return np.nan if i is None else float(eta[i])


def main():
    fdir = sys.argv[1]
    Q = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    L = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    root = os.path.join(fdir, f"q{Q}_levels{L}")
    stem = sys.argv[4] if len(sys.argv) > 4 else os.path.join(root, "compare_q3")
    ref, new = maps(os.path.join(fdir, f"levels{L}")), maps(os.path.join(root, f"levels{L}"))
    ds = sorted(set(ref) & set(new))
    if not ds:
        sys.exit("no common detunings yet")
    lines = [f"3 vs {Q} transmon levels, {L} coupler levels, {len(ds)} detunings "
             f"({ds[0]:+.0f}..{ds[-1]:+.0f} MHz); |eta| <= {ETA_PEAK} unless noted", ""]
    meet = {n: np.full((2, len(ds)), np.nan) for n in M.PROCESSES}
    split = []
    hw_map = []          # (len(ds), n_eta) doublet-branch weight on transmon >= 3
    hw_rows = []
    brk_rows = []
    brk = np.full((len(ds), 3, len(COLS)), np.nan)    # (break 3 lvl, break Q lvl, high onset)
    for j, d in enumerate(ds):
        t3, tq = M.load(ref[d]), M.load(new[d])
        for n, (i, f, _k, _lab) in M.PROCESSES.items():
            meet[n][0, j] = A.meet_eta(t3, i, f)
            meet[n][1, j] = A.meet_eta(tq, i, f)
        split.append((splitting(t3), splitting(tq)))
        z = np.load(new[d])
        eta = z["eta"]
        lab = [str(x) for x in z["labels"]]
        high = np.array([max(occ(x)[:2]) >= 3 for x in lab])
        cols = {str(k): z["columns"][i] for i, k in enumerate(z["column_keys"])}
        sel = eta <= ETA_PEAK + 1e-9
        hw_map.append(0.5 * (cols["100"][:, high].sum(1) + cols["010"][:, high].sum(1)))
        row = [f"{d:+5.0f}"]
        for k in ("000", "100", "010", "110"):
            W = cols[k][:, high]
            tot = W.sum(1)
            jm = int(np.argmax(np.where(sel, tot, -1)))
            p = int(np.argmax(W[jm]))
            name = np.array(lab)[high][p]
            row.append(f"{k}: {tot[sel].max():.1e} (top |{name}> {W[jm, p]:.1e} @ {eta[jm]:.2f})")
        hw_rows.append("  ".join(row))
        parts = [f"{d:+5.0f}"]
        for c, k in enumerate(COLS):
            b3, bq = break_eta(t3, k), break_eta(tq, k)
            hi = onset(eta, cols[k][:, high].sum(1), HIGH_MIN)
            brk[j, :, c] = b3, bq, hi
            early = (np.isfinite(bq) and (np.isnan(b3) or bq < b3 - 0.03)) or \
                    (np.isfinite(hi) and (np.isnan(b3) or hi < b3 - 0.03))
            f = lambda x: "  -  " if np.isnan(x) else f"{x:.3f}"
            parts.append(f"{k}: {f(b3)} {f(bq)} {f(hi)}{' !' if early else '  '}")
        brk_rows.append("  ".join(parts))
    split = np.array(split)                               # (n_d, 2, n_eta)
    hw_map = np.array(hw_map)

    lines.append("1. resonance drive eta_meet (3 lvl -> %d lvl); '-' = none up to %.1f" % (Q, eta.max()))
    for n in M.PROCESSES:
        lines.append(f"  {n}")
        for j, d in enumerate(ds):
            a, b = meet[n][:, j]
            if np.isnan(a) and np.isnan(b):
                continue
            fa = "-" if np.isnan(a) else f"{a:.3f}"
            fb = "-" if np.isnan(b) else f"{b:.3f}"
            flag = "" if (np.isnan(a) == np.isnan(b)) and (np.isnan(a) or abs(a - b) < 0.03) else "   <-- differs"
            lines.append(f"    {d:+5.0f} MHz: {fa:>6s} -> {fb:>6s}{flag}")
    lines += ["", f"2. computational-branch weight on transmon >= |3> states (max over |eta| <= {ETA_PEAK})"]
    lines += ["  " + r for r in hw_rows]
    lines += ["", f"4. breakdown |eta| of each computational branch: manifold weight < {BREAK_MIN} at 3 lvl, "
              f"at {Q} lvl, and first |eta| with > {HIGH_MIN:g} on transmon >= |3>  ('!' = {Q} lvl "
              "breaks, or reaches |3>, before the 3-level map breaks; '-' = never up to "
              f"{eta.max():g})"]
    lines += ["  " + r for r in brk_rows]
    n_early = int(sum(r.count("!") for r in brk_rows))
    lines.append(f"  -> {n_early} branch-detuning pairs flagged '!'")
    lines += ["", "3. doublet splitting eps_010 - eps_100 - w_p (MHz): 3 lvl / %d lvl / diff, at |eta| 0.65, 1.0, 1.3" % Q]
    for j, d in enumerate(ds):
        parts = []
        for e in (0.65, 1.0, 1.3):
            i = int(np.argmin(np.abs(eta - e)))
            a, b = split[j, 0, i], split[j, 1, i]
            parts.append(f"{a:+8.2f} / {b:+8.2f} / {b - a:+6.2f}")
        lines.append(f"  {d:+5.0f}: " + "   ".join(parts))
    open(stem + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for c, (n, (_i, _f, _k, lab)) in zip(cyc, M.PROCESSES.items()):
        ax[0].plot(ds, meet[n][0], "o", ms=3, mfc="none", color=c)
        ax[0].plot(ds, meet[n][1], "-", lw=1, color=c, label=lab)
    ax[0].set(xlabel=r"$\delta$ (MHz)", ylabel=r"resonance drive $|\eta|^*$",
              title=f"markers: 3 levels, lines: {Q} levels")
    ax[0].legend(fontsize=5.5, loc="lower left")
    im = ax[1].pcolormesh(ds, eta, np.log10(np.maximum(hw_map.T, 1e-8)), shading="nearest",
                          vmin=-6, vmax=0, cmap="magma")
    fig.colorbar(im, ax=ax[1], label=r"$\log_{10}$ weight on transmon $\geq|3\rangle$")
    ax[1].axhline(ETA_PEAK, color="w", lw=0.6, ls="--")
    ax[1].set(xlabel=r"$\delta$ (MHz)", ylabel=r"$|\eta|$", title=r"$|100\rangle/|010\rangle$ branches")
    im = ax[2].pcolormesh(ds, eta, (split[:, 1] - split[:, 0]).T, shading="nearest",
                          cmap="RdBu_r", vmin=-5, vmax=5)
    fig.colorbar(im, ax=ax[2], label=f"doublet splitting, {Q} lvl - 3 lvl (MHz)")
    ax[2].axhline(ETA_PEAK, color="k", lw=0.6, ls="--")
    ax[2].set(xlabel=r"$\delta$ (MHz)", ylabel=r"$|\eta|$")
    f_p0 = float(np.load(new[ds[0]])["w_p_GHz"]) - ds[0] * 1e-3
    for a in ax:
        for f in SPIKES:
            a.axvline((f - f_p0) * 1e3, color="0.5", lw=0.5, ls=":")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    print("wrote", stem + ".{txt,png,pdf}")


if __name__ == "__main__":
    main()
