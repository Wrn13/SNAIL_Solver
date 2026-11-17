"""Leakage map of the g4 scan with the FIRST-ORDER pump resonances drawn on (2026-11-16).

A first-order process is one matrix element of a single Hamiltonian term, g3 X_S^3 or
g4 X_S^4, with X_S = s + lam_a a + lam_b b + eta(t) + h.c.: it moves the state by
(da, db, dc) quanta and absorbs k pump photons (k < 0: emits) with
|da| + |db| + |dc| + |k| <= 3 (g3) or 4 (g4). Its resonance is

    E(dest) - E(src) = k w_p

with E the static dressed energies (16 coupler levels, the scan's H, so qubit alpha, the
coupler Kerr K(g4) and the dispersive shifts are in; w_b = w_a + w_p moves with the pump).
Sources: the computational states |ab0>; destinations: any non-computational state.
Lines are the drive-free (|eta| -> 0) resonances; the pulse's Stark shift (up to hundreds of
MHz at |eta| = 2) moves the swept band off the line, so a band sits next to (not on) its line.

    plot_kf_g4_first_order.py [OUT] [--max-order 4] [--g4-step 0.25] [--wp-step 0.02]
writes OUT/figs/g4_leak_first_order.png and OUT/figs/first_order_lines.json
"""
import argparse
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
TWO_PI = 2 * np.pi
# physical name of each family (letters in order of w_p, as plotted)
FAMILY = {"A": "|11> -> |02> (B 1->2, A 1->0), 2 pump photons emitted (w_p + alpha = -2 w_p)",
          "B": "the same, 1 pump photon emitted (w_p + alpha = -w_p)",
          "C": "|11> -> |20> (A 1->2, B 1->0), 2 pump photons emitted",
          "D": "qubit B -> coupler with 2 pump photons (w_s - w_b = 2 w_p)",
          "E": "qubit -> coupler conversion: B with 1 photon (w_s - w_b = w_p), A with 2",
          "F": "qubit A 1->2 (and |110>->|210>) with 3 pump photons",
          "G": "qubit A -> coupler conversion, 1 pump photon (w_s - w_a = w_p)",
          "H": "coupler 0->1 with 3 pump photons (w_s = 3 w_p), any qubit state",
          "I": "qubit 1->2 transitions with 2-3 pump photons (w_a + alpha = 2 w_p)"}
COMP = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]


def spectrum(dev, wp):
    """Dressed energies (GHz) keyed by bare label (a, b, c), as leak_sweep_gpu.prepare's H."""
    import leak_sweep_gpu as G
    from snail_solver.floquet import model_from_coupler
    p = G.prepare(dev, wp, 2.0, 16)
    cpl = p["cpl"]
    m = model_from_coupler(cpl, wp)
    P = np.eye(m.H0.shape[0], dtype=complex)
    H = m.H0.copy()
    for n in range(1, max(m.g_n) + 1):
        P = P @ m.Xs
        H = H + m.g_n.get(n, 0.0) * P
    E, V = np.linalg.eigh(H)
    dims = list(cpl.dims)
    out = {}
    for j in range(len(E)):
        lab = tuple(int(x) for x in np.unravel_index(int(np.argmax(np.abs(V[:, j]) ** 2)), dims))
        if lab not in out:
            out[lab] = E[j] / TWO_PI
    return out


def processes(max_order, labels):
    procs = []
    for src in COMP:
        for dst in labels:
            if dst in COMP or max(dst[:2]) > 2:
                continue
            d = [dst[i] - src[i] for i in range(3)]
            n = sum(abs(x) for x in d)
            for k in range(-max_order, max_order + 1):
                if k != 0 and n + abs(k) <= max_order:
                    procs.append((src, dst, k))
    return procs


def compute_lines(out, max_order, g4s, wps):
    import pickle
    cache = os.path.join(out, "figs", "first_order_spectra.pkl")
    tab = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for g4 in g4s:
        if g4 in tab and len(tab[g4]) == len(wps):
            continue
        dev = os.path.join(out, "g4_" + f"{g4:.2f}".replace(".", "p"), "device.json")
        tab[g4] = [spectrum(dev, w) for w in wps]
        print(f"g4 {g4:.2f} spectra done", flush=True)
        pickle.dump(tab, open(cache, "wb"))
    labels = set(tab[g4s[0]][0])
    lines = {}
    for src, dst, k in processes(max_order, labels):
        pts = []
        for g4 in g4s:
            f = np.array([S.get(dst, np.nan) - S.get(src, np.nan) - k * w   # nan: label lost
                          for S, w in zip(tab[g4], wps)])
            for i in np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
                w0 = wps[i] - f[i] * (wps[i + 1] - wps[i]) / (f[i + 1] - f[i])
                pts.append((g4, float(w0)))
        if pts:
            lines[f"{src}|{dst}|{k}"] = pts
    return lines


def ket(s):
    return f"|{s[0]}{s[1]}{s[2]}⟩"


def describe(src, dst, k):
    order = sum(abs(dst[i] - src[i]) for i in range(3)) + abs(k)
    ph = f"{abs(k)} pump photon{'s' if abs(k) > 1 else ''} {'absorbed' if k > 0 else 'emitted'}"
    return f"{ket(src)}→{ket(dst)}, {ph} (order {order}, {'g3' if order == 3 else 'g4'})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="results/g4_scan/kf_g4_scan_eta2_2026-11-10")
    ap.add_argument("--max-order", type=int, default=4)
    ap.add_argument("--g4-step", type=float, default=0.5)
    ap.add_argument("--wp-step", type=float, default=0.02)
    ap.add_argument("--replot", action="store_true", help="reuse first_order_lines.json")
    a = ap.parse_args()
    js = os.path.join(a.out, "figs", "first_order_lines.json")
    if a.replot:
        lines = json.load(open(js))
    else:
        g4s = [round(x, 2) for x in np.arange(0.0, 6.0001, a.g4_step)]
        wps = np.round(np.arange(0.01, 2.0401, a.wp_step), 4)
        lines = compute_lines(a.out, a.max_order, g4s, wps)
        json.dump(lines, open(js, "w"), indent=0)
    for key, pts in sorted(lines.items(), key=lambda kv: np.mean([p[1] for p in kv[1]])):
        w = [p[1] for p in pts]
        print(f"{key:28s} w_p {min(w):.3f}..{max(w):.3f}")

    import plot_kf_g4_valid as P
    data = P.load(a.out)
    g4v = sorted(data)
    wv = sorted({w for g in g4v for w in data[g]})
    wi = {w: i for i, w in enumerate(wv)}
    Z = np.full((len(g4v), len(wv)), np.nan)
    for r, g in enumerate(g4v):
        for w, (L, _t) in data[g].items():
            Z[r, wi[w]] = max(L, 1e-6)
    ew = np.r_[wv[0] - 0.0005, np.array(wv[:-1]) + 0.0005, wv[-1] + 0.0005]
    eg = np.r_[g4v[0] - 0.025, (np.array(g4v[:-1]) + np.array(g4v[1:])) / 2, g4v[-1] + 0.025]

    fig, ax = plt.subplots(figsize=(17, 11))
    ax.pcolormesh(ew, eg, Z, norm=mcolors.LogNorm(1e-4, 1), cmap="magma_r", shading="flat",
                  rasterized=True)
    # lines that coincide (the same process seen from different spectator states, or
    # different processes at the same pump frequency) form one FAMILY: one colour, one letter
    procs = sorted(lines, key=lambda k: np.mean([p[1] for p in lines[k]]))
    fams = []
    for key in procs:
        m = np.mean([p[1] for p in lines[key]])
        if fams and m - fams[-1]["m"] < 0.012:
            fams[-1]["keys"].append(key)
        else:
            fams.append({"m": m, "keys": [key]})
    cols = ["#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#e377c2", "#bcbd22", "#ff7f0e",
            "#8c564b", "#d62728", "#7f7f7f"]
    legend = []
    for n, fam in enumerate(fams):
        c = cols[n % len(cols)]
        L = chr(ord("A") + n)
        lo, hi = 9, -9
        for key in fam["keys"]:
            pts = sorted(lines[key])
            g, w = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            ax.plot(w, g, color=c, lw=1.8, ls="--")
            lo, hi = min(lo, w.min()), max(hi, w.max())
        ax.annotate(L, (fam["m"], eg[-1]), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=12, fontweight="bold", color=c,
                    annotation_clip=False)
        items = []
        for key in fam["keys"]:
            src, dst, k = key.split("|")
            src, dst, k = eval(src), eval(dst), int(k)
            order = sum(abs(dst[i] - src[i]) for i in range(3)) + abs(k)
            items.append(f"{ket(src)}→{ket(dst)} k={k:+d} ({'g3' if order == 3 else 'g4'})")
        rng = f"{lo:.2f}" if hi - lo < 0.005 else f"{lo:.2f}–{hi:.2f}"
        legend.append(plt.Line2D([], [], color=c, ls="--", lw=2,
                                 label=f"{L}  {rng} GHz:  {FAMILY.get(L, '')}" + "\n      "
                                 + ",  ".join(items)))
    ax.axhline(3.54, color="#2a78d6", ls=":", lw=1)
    ax.set_xlim(wv[0], wv[-1])
    ax.set_ylim(eg[0], eg[-1])
    ax.set_xlabel("ω_p (GHz)")
    ax.set_ylabel("g4 (MHz)")
    ax.set_title("Uncalibrated gate leakage (|η| = 2.0, 16 coupler levels) with the first-order pump "
                 "resonances E(dest) − E(src) = k ω_p\n(dressed static energies, |η| → 0; the pulse's "
                 "Stark shift moves each swept band off its line)", pad=26)
    ax.set_yticks(np.arange(0, 6.01, 0.5))
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9,
              frameon=False)
    fig.tight_layout()
    pth = os.path.join(a.out, "figs", "g4_leak_first_order.png")
    fig.savefig(pth, dpi=130)
    print(pth)


if __name__ == "__main__":
    main()
