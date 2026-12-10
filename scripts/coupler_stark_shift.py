"""Pump-induced Stark shift of the coupler (transmon-quartic model, coupler mode alone).

H(t) = w_s n + g3 Phi^3 + g4 Phi^4,  Phi = (s + s^dag) + 2|eta| cos(w_p t)
-- the charge pump displaces the coupler, s -> s + eta e^{-i w_p t} (transmon_quartic_coupler.py), and
the frame frequency of the coupler is the measured w_s (renormalize = "transmon" leaves the SNAIL
terms un-renormalized, as in the sweeps). Powers are built with `pad` extra levels and projected,
as transmon_quartic_coupler does. Qubits are left out (lambda = 0.1 -> their back-action on the
coupler frequency is O(lambda^2)).

Floquet: U(T) over one pump period (4th-order Magnus, dt = 1 ps), quasienergies e^{-i eps T}. |eta| is ramped in small
steps and the Floquet states continuous with Fock |0>, |1> are followed by overlap; the coupler
frequency is eps_1 - eps_0, unwrapped mod w_p to the branch closest to the previous step. The Stark
shift is its change from |eta| = 0.

    coupler_stark_shift.py OUT [--N 30] [--workers 14]   -> OUT/stark.json, OUT/figs/coupler_stark.png
    coupler_stark_shift.py OUT --check                    -> N = 24 / 30 / 36 at a few points
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

TWO_PI = 2 * np.pi
W_S, G3 = 4.7, 0.060                          # GHz (device of the g3 = 60 TQ maps)


def ops(N, pad=2):
    M = N + pad
    a = np.diag(np.sqrt(np.arange(1, M)), 1)
    x = a + a.T
    P = lambda A: A[:N, :N]
    return P(x), P(x @ x), P(x @ x @ x), P(x @ x @ x @ x), np.arange(N, dtype=float)


# 4th-order commutator-free Magnus (as jax_engine's CF4): two Gauss nodes, two exponentials/step
_C = (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6)
_W = ((0.25 + np.sqrt(3) / 6, 0.25 - np.sqrt(3) / 6), (0.25 - np.sqrt(3) / 6, 0.25 + np.sqrt(3) / 6))
DT = 0.001                                    # ns; checked against 0.0005 (--check)


def _expmh(H, dt):
    e, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * e * dt)) @ V.T


def floquet(wp, eta, g4, N, O=None, dt=None):
    """Quasienergies (GHz, mod wp) and Floquet states (columns) of one pump period."""
    x1, x2, x3, x4, n = O or ops(N)
    g3, g4 = G3 * TWO_PI, g4 * TWO_PI
    H0 = W_S * TWO_PI * np.diag(n) + g3 * x3 + g4 * x4
    I = np.eye(N)
    T = 1.0 / wp
    w = wp * TWO_PI
    nst = int(np.ceil(T / (dt or DT)))
    h = T / nst

    def H(t):
        xi = 2 * eta * np.cos(w * t)
        return (H0 + g3 * (3 * xi * x2 + 3 * xi ** 2 * x1 + xi ** 3 * I)
                + g4 * (4 * xi * x3 + 6 * xi ** 2 * x2 + 4 * xi ** 3 * x1 + xi ** 4 * I))

    U = I.astype(complex)
    for k in range(nst):
        t0 = k * h
        H1, H2 = H(t0 + _C[0] * h), H(t0 + _C[1] * h)
        for w1, w2 in _W:
            U = _expmh(w1 * H1 + w2 * H2, h) @ U
    ev, V = np.linalg.eig(U)
    eps = -np.angle(ev) / (TWO_PI * T)        # GHz, mod wp
    return eps, V


def unwrap(e, ref, wp):
    return e + wp * np.round((ref - e) / wp)


def track(args):
    wp, g4, etas, N = args
    O = ops(N)
    prev = np.eye(N)[:, :2]
    f0 = None
    out = []
    for eta in etas:
        eps, V = floquet(wp, eta, g4, N, O)
        idx = []
        for k in range(2):
            ov = np.abs(V.conj().T @ prev[:, k]) ** 2
            idx.append(int(np.argmax(ov)))
        ovl = [float(np.abs(V[:, idx[k]].conj() @ prev[:, k]) ** 2) for k in range(2)]
        f = eps[idx[1]] - eps[idx[0]]
        ref = W_S if f0 is None else out[-1]["f01"]
        f = unwrap(f, ref, wp)
        if f0 is None:
            f0 = f
        # populations of the tracked |1> on the Fock basis -> <n> as a heating diagnostic
        n1 = float(np.sum(np.arange(N) * np.abs(V[:, idx[1]]) ** 2))
        out.append({"eta": float(eta), "f01": float(f), "shift_MHz": float((f - f0) * 1e3),
                    "overlap_min": float(min(ovl)), "n_of_1": n1,
                    "top_pop": float(np.max(np.abs(V[-3:, idx[:2]]) ** 2))})
        prev = V[:, idx]
    return {"wp": wp, "g4_MHz": g4 * 1e3, "N": N, "rows": out}


def plot(out, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ramps = [r for r in res if r["kind"] == "ramp"]
    sweep = [r for r in res if r["kind"] == "wp_sweep"]
    wps = sorted({r["wp"] for r in ramps})
    g4s = sorted({r["g4_MHz"] for r in ramps})
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, len(wps), height_ratios=[1, 1.1], hspace=0.32, wspace=0.25)
    cols = {g: c for g, c in zip(g4s, ("#1b6fd6", "#111111", "#d6331b", "#2a9d4a", "#8e44ad"))}
    for j, wp in enumerate(wps):
        ax = fig.add_subplot(gs[0, j])
        for r in ramps:
            if r["wp"] != wp:
                continue
            e = np.array([x["eta"] for x in r["rows"]])
            s = np.array([x["shift_MHz"] for x in r["rows"]])
            bad = np.array([x["overlap_min"] < 0.5 for x in r["rows"]])
            g = r["g4_MHz"]
            lab = f"g4 = {g:g} MHz" + ("  (Kerr-free)" if abs(g - 3.54) < 1e-6 else "")
            ax.plot(e, s, "-", color=cols[g], lw=1.6 if abs(g - 3.54) < 1e-6 else 1.0, label=lab)
            if bad.any():
                ax.plot(e[bad], s[bad], "x", color=cols[g], ms=4)
        ax.axvline(2.0, color="0.5", lw=0.7, ls="--")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_title(f"pump w_p = {wp:g} GHz", fontsize=10)
        ax.set_xlabel("pump displacement |η|")
        if j == 0:
            ax.set_ylabel("coupler Stark shift (MHz)")
            ax.legend(fontsize=8, frameon=False)
        ax.grid(True, color="0.92")
    ax = fig.add_subplot(gs[1, :])
    for r in sweep:
        w = np.array(r["wp_list"])
        s = np.array(r["shift_MHz"])
        ok = np.array(r["overlap_ok"])
        # a point whose tracked state was lost (an avoided crossing with a multiphoton level)
        # has no meaningful "shift": drawn as an x on the axis floor, not on the line
        ax.plot(w[ok], s[ok], ".-", color=cols.get(r["g4_MHz"], "k"), lw=1.0, ms=3,
                label=f"g4 = {r['g4_MHz']:g} MHz, |η| = {r['eta']:g}")
        lo = np.percentile(s[ok], 1) - 30
        ax.plot(w[~ok], np.full((~ok).sum(), lo + 5), "x", color="#d6331b", ms=5,
                label="tracking lost (resonance)")
        ax.set_ylim(lo, np.percentile(s[ok], 99.5) + 30)
    for n in range(2, 12):
        if 0.1 <= W_S / n <= 2.0:
            ax.axvline(W_S / n, color="0.6", lw=0.6, ls=":")
            ax.text(W_S / n, 1.0, f"w_s/{n}", transform=ax.get_xaxis_transform(), fontsize=7,
                    ha="center", va="bottom", color="0.4")
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xlabel("pump frequency w_p (GHz)")
    ax.set_ylabel("coupler Stark shift (MHz)")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(True, color="0.92")
    ax.set_title("Stark shift at the gate drive |η| = 2 vs pump frequency (10 MHz steps; dotted: bare w_s/n)", fontsize=10)
    fig.suptitle("Pump-induced Stark shift of the coupler (TQ model, g3 = 60 MHz, w_s = 4.7 GHz, coupler "
                 "alone, Floquet); dashed |η| = 2.0 = the sweeps' drive", fontsize=11)
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    fig.savefig(os.path.join(out, "figs", "coupler_stark.png"), dpi=140, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--N", type=int, default=30)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw from OUT/stark.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.replot:
        plot(a.out, json.load(open(os.path.join(a.out, "stark.json"))))
        return
    etas = np.round(np.arange(0, 3.0001, 0.05), 3)
    if a.check:
        global DT
        for wp, g4 in ((0.372, 0.00354), (1.0, 0.00354), (1.85, 0.00354), (1.0, 0.0)):
            e2 = [x for x in etas if x <= 2.0 + 1e-9]
            r = {}
            for N, dt in ((24, 0.001), (30, 0.001), (36, 0.001), (30, 0.0005)):
                DT = dt
                r[(N, dt)] = track((wp, g4, e2, N))["rows"][-1]
            DT = 0.001
            print(f"w_p {wp} g4 {g4*1e3:g}: shift at |eta| 2 = " +
                  ", ".join(f"N{N}/dt{dt*1e3:g}ps {v['shift_MHz']:+.3f} (top {v['top_pop']:.0e})"
                            for (N, dt), v in r.items()), flush=True)
        return
    jobs, kinds = [], []
    for wp in (0.372, 1.0, 1.85):
        for g4 in (0.002, 0.00354, 0.005):   # g4 = 0 (bare cubic) has no converged answer (--check)
            jobs.append((wp, g4, etas, a.N)); kinds.append(("ramp", None))
    wp_list = np.round(np.arange(0.10, 2.0001, 0.01), 3)
    e2 = np.round(np.arange(0, 2.0001, 0.05), 3)
    for g4 in (0.00354,):
        for wp in wp_list:
            jobs.append((wp, g4, e2, a.N)); kinds.append(("sweep", g4))
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(track, jobs, chunksize=1))
    res = [dict(r, kind="ramp") for r, (k, _) in zip(out, kinds) if k == "ramp"]
    for g4 in (0.00354,):
        sw = [r for r, (k, g) in zip(out, kinds) if k == "sweep" and g == g4]
        res.append({"kind": "wp_sweep", "g4_MHz": g4 * 1e3, "eta": 2.0,
                    "wp_list": [r["wp"] for r in sw],
                    "shift_MHz": [r["rows"][-1]["shift_MHz"] for r in sw],
                    "overlap_ok": [min(x["overlap_min"] for x in r["rows"]) >= 0.5 for r in sw],
                    "rows": [r["rows"] for r in sw]})
    json.dump(res, open(os.path.join(a.out, "stark.json"), "w"))
    plot(a.out, res)
    print("->", os.path.join(a.out, "figs", "coupler_stark.png"))


if __name__ == "__main__":
    main()
