"""Fit the dark lines of the g4 x w_p leakage map as Stark-shifted coupler subharmonics (2026-11-16).

Assumption (user, 2026-11-16): the dark lines next to w_s/n, n = 3..7, ARE the coupler
subharmonic resonances. Model for line n:

    w_p,n(g4) = (w_s(g4) + Delta_n(g4)) / n

w_s(g4): dressed static |000> -> |001> (OUT/figs/first_order_spectra.pkl); Delta_n(g4): the
coupler frequency shift the line implies.

Line score of a pump frequency w in one g4 row (log10 leakage smoothed over 3 MHz in w_p):
    s(w) = 2 log10 L(w) - (log10 L(w - d) + log10 L(w + d)) / 2,    d = --side MHz
large for a narrow dark line, ~0 on a uniformly dark plateau (e.g. the heating background
below g4 ~ 1.6 MHz), negative off the line.

Fit, per line n, g4 from --g4-min (default 1.0) to 6 MHz:
 1. reference shape Delta_ref(g4): n = 5 and 6 (the two clean lines) fitted jointly to the image
    (grid search maximizing the mean s along both curves; Delta cubic through 4 g4 nodes);
 2. ridge refinement, seeded by Delta_ref: per row the w of maximal s within +-tol/n of the
    curve; rows with s > --min-score are ON the line; weighted least squares of Delta_obs on
    those rows, tol shrinking 80 -> 30 MHz. Free cubic if the on-line rows span >= 3.5 MHz of g4
    with >= 60 rows (n = 5, 6), else Delta_n = a + b Delta_ref (offset and scale only: a free
    cubic on a broken line bends away where the line is missing).
--side-n widens d for a line that is broad in w_p (n = 4: ~25 MHz wide above g4 ~ 3.3, crossed
by the conversion-band fringes; with d = 8 MHz its middle scores as a plateau and is lost).
The curve is drawn solid where rows are on the line and dotted elsewhere (extrapolation).

    fit_kf_g4_coupler_bands.py [OUT] [--g4-min 1.0]
Also the two-photon line |000> -> |002> (5 w_p = 2 w_s + K), its shift seeded as 2 Delta_ref.
writes OUT/figs/coupler_band_fit.png and OUT/figs/coupler_band_fit.json
"""
import argparse
import itertools
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NODES = np.array([1.0, 8 / 3, 13 / 3, 6.0])     # cubic Delta(g4) through these g4 values
NS = (3, 4, 5, 6, 7)
# lines: key -> (pump photons k, coupler quanta m, destination), resonance E(dest) - E(000) = k w_p;
# the coupler shift of |00m> is seeded as m * Delta_ref. "002": the two-photon line
# |000> -> |002> with 5 pump photons, 5 w_p = 2 w_s + K (+ its Stark shift).
LINES = {**{str(n): (n, 1, (0, 0, 1)) for n in NS}, "002": (5, 2, (0, 0, 2))}
LABEL = {**{str(n): f"ω_s/{n}" for n in NS}, "002": "(2ω_s+K)/5"}


def load_map(out):
    import plot_kf_g4_valid as P
    data = P.load(out)
    g4v = np.array(sorted(data))
    wv = np.round(np.arange(0.010, 2.0005, 0.001), 3)
    Z = np.array([[data[g].get(w, (np.nan,))[0] for w in wv] for g in g4v])
    return g4v, wv, Z


def static_tr(out, dst=(0, 0, 1)):
    """Drive-free transition frequency E(dst) - E(000) (GHz) vs g4, median over w_p."""
    tab = pickle.load(open(os.path.join(out, "figs", "first_order_spectra.pkl"), "rb"))
    gs = np.array(sorted(tab))
    ws = np.array([np.nanmedian([S.get(dst, np.nan) - S[(0, 0, 0)] for S in tab[g]]) for g in gs])
    return lambda g: np.interp(g, gs, ws)


def static_ws(out):
    return static_tr(out, (0, 0, 1))


def basis(g):
    """Lagrange basis on NODES at g: (len(NODES), len(g))."""
    g = np.atleast_1d(g)
    return np.array([np.prod([(g - NODES[j]) / (NODES[k] - NODES[j])
                              for j in range(len(NODES)) if j != k], axis=0)
                     for k in range(len(NODES))])


class Line:
    def __init__(self, n, g4v, wv, L, ws, side, g4_min, m=1):
        self.n, self.m = n, m                # pump photons, coupler quanta of the destination
        self.rows = np.where(g4v >= g4_min - 1e-9)[0]
        self.g = g4v[self.rows]
        self.B = basis(self.g)
        self.ws = ws(self.g)
        self.L = L[self.rows]
        self.w0, self.dw, self.side = wv[0], wv[1] - wv[0], side

    def _at(self, w):                       # w: (P, rows) -> smoothed log10 L
        x = (w - self.w0) / self.dw
        i = np.clip(np.floor(x).astype(int), 0, self.L.shape[1] - 2)
        f = x - i
        r = np.arange(len(self.rows))[None, :]
        return (1 - f) * self.L[r, i] + f * self.L[r, i + 1]

    def s(self, w):
        v = 2 * self._at(w) - 0.5 * (self._at(w - self.side) + self._at(w + self.side))
        w_max = self.w0 + self.dw * (self.L.shape[1] - 1)
        off = (w - self.side < self.w0) | (w + self.side > w_max)    # off the map: no information
        return np.where(off, -1.0, v)

    def score(self, P):                     # P: (np, nodes) -> mean line score of each curve
        return self.s((self.ws[None, :] + P @ self.B) / self.n).mean(axis=1)

    def ridge(self, D0, tol):
        """Per row: Delta of max line score within +-tol (GHz, Delta units) of D0; its score."""
        cand = np.arange(-tol, tol + 1e-9, 0.001 * self.n)              # 1 MHz steps in w_p
        W = (self.ws[None, :] + D0[None, :] + cand[:, None]) / self.n   # (cand, rows)
        S = self.s(W)
        k = S.argmax(axis=0)
        r = np.arange(S.shape[1])
        return D0 + cand[k], S[k, r]


def grid_fit(lines, lo=-0.45, hi=0.55):
    best = None
    for step, half in ((0.05, None), (0.01, 0.05), (0.002, 0.01)):
        axes = ([np.arange(lo, hi + 1e-9, step)] * len(NODES) if half is None
                else [np.arange(b - half, b + half + 1e-9, step) for b in best])
        P = np.array(list(itertools.product(*axes)))
        S = np.zeros(len(P))
        for c in range(0, len(P), 20000):
            S[c:c + 20000] = sum(ln.score(P[c:c + 20000]) for ln in lines) / len(lines)
        best = P[int(np.argmax(S))]
    return best


def refine(ln, ref, min_score, tols=(0.08, 0.05, 0.03, 0.03)):
    """Ridge refinement of line ln seeded by the reference node values ref."""
    Dref = ln.m * (ref @ ln.B)
    D = Dref.copy()
    kind = "cubic"
    for tol in tols:
        Dobs, sc = ln.ridge(D, tol)
        on = sc > min_score
        if on.sum() < 4:
            break
        span = ln.g[on].max() - ln.g[on].min()
        if on.sum() >= 60 and span >= 3.5:
            kind = "cubic"
            c = np.polyfit(ln.g[on], Dobs[on], 3, w=sc[on])
            D = np.polyval(c, ln.g)
        else:
            kind = "a + b Delta_ref"
            A = np.c_[np.ones(on.sum()), Dref[on]] * sc[on, None]
            ab = np.linalg.lstsq(A, Dobs[on] * sc[on], rcond=None)[0]
            D = ab[0] + ab[1] * Dref
    p = np.linalg.lstsq(ln.B.T, D, rcond=None)[0]       # exact: D is a cubic in g4
    resid = (Dobs - D)[on]
    return p, {"kind": kind, "on_rows": int(on.sum()), "rows": len(ln.g),
               "on_g4": ln.g[on].tolist(), "on_Delta_MHz": (1e3 * Dobs[on]).round(1).tolist(),
               "rms_MHz": float(1e3 * np.sqrt(np.mean(resid ** 2))) if on.any() else None,
               "mean_score_on": float(sc[on].mean()) if on.any() else None}


def segments(g_on, gap=0.3):
    """Contiguous g4 stretches of the on-line rows (gaps <= gap MHz bridged)."""
    if not len(g_on):
        return []
    seg, a, b = [], g_on[0], g_on[0]
    for g in g_on[1:]:
        if g - b > gap:
            seg.append((a, b))
            a = g
        b = g
    seg.append((a, b))
    return [(float(a), float(b)) for a, b in seg if b - a >= 0.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="results/g4_scan/kf_g4_scan_eta2_2026-11-10")
    ap.add_argument("--g4-min", type=float, default=1.0)
    ap.add_argument("--side", type=float, default=8.0, help="MHz, line-contrast offset")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--side-n", default="4:16", help="per-line d (MHz), e.g. 4:16,002:10")
    a = ap.parse_args()
    g4v, wv, Z = load_map(a.out)
    L = uniform_filter1d(np.log10(np.maximum(np.nan_to_num(Z, nan=1e-6), 1e-6)), 3, axis=1)
    ws = static_ws(a.out)
    tr = {key: static_tr(a.out, dst) for key, (_, _, dst) in LINES.items()}
    side = {key: a.side for key in LINES}
    for kv in filter(None, a.side_n.split(",")):
        k, v = kv.split(":")
        side[k] = float(v)
    lines = {key: Line(k, g4v, wv, L, tr[key], side[key] * 1e-3, a.g4_min, m)
             for key, (k, m, _) in LINES.items()}

    ref = grid_fit([lines["5"], lines["6"]])
    print(f"reference (n = 5, 6 jointly): Delta(nodes {np.round(NODES, 2)}) = "
          f"{np.round(1e3 * ref).astype(int)} MHz", flush=True)
    fits, info = {}, {}
    for n, ln in lines.items():
        fits[n], info[n] = refine(ln, ref, a.min_score)
        info[n]["Delta_nodes_MHz"] = (1e3 * fits[n]).round(1).tolist()
        info[n]["segments_g4"] = segments(np.array(info[n]["on_g4"]))
        print(f"{n:>3s}: {info[n]['kind']:16s} on the line in {info[n]['on_rows']}/{info[n]['rows']} rows, "
              f"segments {[(round(x, 2), round(y, 2)) for x, y in info[n]['segments_g4']]}, "
              f"rms {info[n]['rms_MHz']:.0f} MHz, Delta(nodes) = "
              f"{np.round(1e3 * fits[n]).astype(int)} MHz", flush=True)
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    json.dump({"model": "w_p = (E_dest(g4) + Delta(g4)) / k; lines key: [k, m, dest]; n: w_s/n, "
                        "002: |000> -> |002> (5 w_p = 2 w_s + K), Delta seeded as m Delta_ref",
               "line_defs": LINES, "nodes_g4_MHz": NODES.tolist(),
               "reference_Delta_nodes_MHz": (1e3 * ref).round(1).tolist(), "g4_min": a.g4_min,
               "side_MHz": side, "min_score": a.min_score, "lines": info},
              open(os.path.join(a.out, "figs", "coupler_band_fit.json"), "w"), indent=1)

    # ---- figure ----------------------------------------------------------------------------
    ew = np.r_[wv[0] - 0.0005, wv[:-1] + 0.0005, wv[-1] + 0.0005]
    eg = np.r_[g4v[0] - 0.025, (g4v[:-1] + g4v[1:]) / 2, g4v[-1] + 0.025]
    fig = plt.figure(figsize=(25, 15))
    gsp = fig.add_gridspec(2, 6, height_ratios=[1.25, 1], hspace=0.28, wspace=0.32)
    ax = fig.add_subplot(gsp[0, :5])
    bx = fig.add_subplot(gsp[0, 5])
    pm = ax.pcolormesh(ew, eg, np.maximum(Z, 1e-6), norm=mcolors.LogNorm(1e-4, 1), cmap="magma_r",
                       shading="flat", rasterized=True)
    col = "#22d3ee"
    FREE = "#84cc16"                     # drive-free lines: lime, long dashes
    g0 = np.linspace(0, 6, 200)
    gall = np.linspace(a.g4_min, 6, 300)

    def curve(key, g):
        return (tr[key](g) + fits[key] @ basis(g)) / LINES[key][0]

    def draw(axis, n, lw):
        axis.plot(tr[n](g0) / LINES[n][0], g0, color=FREE, lw=1.3, ls=(0, (6, 3)))
        w = curve(n, gall)
        axis.plot(w, gall, color=col, lw=lw * 0.5, ls=(0, (1, 1.5)))
        for s0, s1 in info[n]["segments_g4"]:
            m = (gall >= s0) & (gall <= s1)
            axis.plot(w[m], gall[m], color=col, lw=lw)
        return w

    for n in LINES:
        w = draw(ax, n, 2.6)
        ax.annotate(LABEL[n], (min(w[-1], 1.985), 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", color="#0e7490",
                    fontsize=11, fontweight="bold")
    ax.axhline(3.54, color="#2a78d6", ls=":", lw=1)
    ax.set_xlim(0.6, 2.0)
    ax.set_ylim(eg[0], eg[-1])
    ax.set_yticks(np.arange(0, 6.01, 0.5))
    ax.set_xlabel("ω_p (GHz)")
    ax.set_ylabel("g4 (MHz)")
    ax.set_title("Dark leakage lines of the uncalibrated gate (|η| = 2.0) are Stark-shifted coupler "
                 "resonances\n"
                 "ω_s/n lines:  n ω_p = ω_s + Δ   (|000⟩→|001⟩, n = 3…7)        two-photon line:  "
                 "5 ω_p = 2ω_s + K + Δ_002   (|000⟩→|002⟩)\n"
                 "solid cyan: fitted where the line is visible   ·   dotted cyan: extrapolated   ·   "
                 "dashed green: drive-free position (Δ = 0)", pad=24)
    fig.colorbar(pm, ax=ax, label="leakage", pad=0.01, fraction=0.025)
    cs = plt.cm.viridis(np.linspace(0, 0.9, len(LINES)))
    for c, n in zip(cs, LINES):
        mq = LINES[n][1]
        bx.plot(info[n]["on_g4"], np.array(info[n]["on_Delta_MHz"]) / mq, ".", color=c, ms=3)
        bx.plot(gall, 1e3 * (fits[n] @ basis(gall)) / mq, color=c, lw=1.8,
                ls="-" if mq == 1 else "--",
                label=(f"Δ_{n}" if mq == 1 else f"Δ_{n} / {mq}")
                + f"  ({info[n]['kind']}, rms {info[n]['rms_MHz']:.0f} MHz)")
    bx.axhline(0, color="#aaa", lw=0.8)
    bx.axvline(3.54, color="#2a78d6", ls=":", lw=1)
    bx.set_xlabel("g4 (MHz)")
    bx.set_ylabel("coupler shift per quantum:  (k ω_p − E_dest) / m  (MHz)")
    bx.yaxis.set_label_position("right")
    bx.yaxis.tick_right()
    bx.set_title("Fitted coupler shift Δ per quantum\n(dots: rows where the line is visible)")
    bx.legend(fontsize=8)
    for k, n in enumerate(LINES):
        zx = fig.add_subplot(gsp[1, k])
        cv = curve(n, gall)
        kk = LINES[n][0]
        m = (wv >= min(cv.min(), tr[n](0.0) / kk) - 0.06 / kk) & (wv <= cv.max() + 0.15 / kk)
        zx.pcolormesh(wv[m], g4v, np.maximum(Z[:, m], 1e-6), norm=mcolors.LogNorm(1e-3, 1),
                      cmap="magma_r", shading="nearest", rasterized=True)
        draw(zx, n, 2.2)
        zx.set_xlim(wv[m][0], wv[m][-1])
        zx.set_ylim(0.8, 6)
        zx.set_title(f"{LABEL[n]}  (zoom)")
        zx.set_xlabel("ω_p (GHz)")
        zx.tick_params(axis="x", labelsize=8)
    pth = os.path.join(a.out, "figs", "coupler_band_fit.png")
    fig.savefig(pth, dpi=110, bbox_inches="tight")
    print(pth)


if __name__ == "__main__":
    main()
