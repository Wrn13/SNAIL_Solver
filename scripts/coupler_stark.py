"""Pump Stark shift of the coupler 0->1 frequency vs |eta|, coupler-only Floquet (2026-11-16).

The scan's Floquet model (floquet.model_from_coupler) restricted to the qubits' ground state
(dimension = coupler levels), so a period propagator costs milliseconds. The diabatic energy
of |n> is the centroid of its weight over ALL Floquet modes, each folded into the zone around
the previous |eta| step's value: for a state mixed with a multiphoton partner this is its
diabatic (unmixed) energy, so the resonance it is swept through is not jumped onto.

    from coupler_stark import coupler_model, w01_vs_eta
    m = coupler_model(device_json, w_p_GHz)        # reduced FloquetModel
    eta, w01_GHz = w01_vs_eta(m, etas)             # w01(|eta|), w01[0] = static dressed
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
TWO_PI = 2 * np.pi


def coupler_model(dev, w_p):
    import leak_sweep_gpu as G
    from snail_solver.floquet import FloquetModel, model_from_coupler
    p = G.prepare(dev, w_p, 2.0, 16)
    m = model_from_coupler(p["cpl"], w_p)
    nc = m.dims[2]
    idx = [m.fock_index([0, 0, c]) for c in range(nc)]
    sub = np.ix_(idx, idx)
    return FloquetModel(H0=m.H0[sub], Xs=m.Xs[sub], g_n=m.g_n, w_p=m.w_p, dims=(1, 1, nc),
                        fock_index=lambda occ: int(occ[2]))


def w01_vs_eta(m, etas, n_steps=800):
    from snail_solver.floquet import period_propagator, quasienergies
    prev = None
    out = []
    for eta in etas:
        eps, V = quasienergies(m, period_propagator(m, float(eta), n_steps))
        if prev is None:   # static: diagonalise A0 + static parts via eta = 0 Floquet modes
            prev = [float(eps[int(np.argmax(np.abs(V[s]) ** 2))]) for s in (0, 1)]
        E = []
        for s in (0, 1):
            w = np.abs(V[s]) ** 2
            e = prev[s] + (eps - prev[s] + 0.5 * m.w_p) % m.w_p - 0.5 * m.w_p
            E.append(float(w @ e / w.sum()))
        prev = E
        out.append(E)
    out = np.array(out)
    # E1 - E0 is defined modulo w_p; the static value fixes the branch
    return np.asarray(etas), out[:, 1] - out[:, 0]


def swept_subharmonic(dev, n, w01_static_GHz, etas, jump_MHz=60.0):
    """Pump frequencies w_p(|eta|) = w01(|eta|) / n of the n-th coupler subharmonic.

    The Stark shift is taken off resonance -- averaged over pumps halfway to the neighbouring
    subharmonics, w01/(n -+ 1/2) -- since right at the resonance |1> is mixed with its
    n-photon partner. Returns (etas, w_p_GHz) up to the first |eta| step whose shift jumps by
    more than jump_MHz (a crossing the tracking cannot follow)."""
    shifts = []
    for nn in (n - 0.5, n + 0.5):
        m = coupler_model(dev, w01_static_GHz / nn)
        e, d = w01_vs_eta(m, etas)
        shifts.append((d - d[0]) / TWO_PI)
    s = 0.5 * (shifts[0] + shifts[1])
    ok = len(s)
    for i in range(1, len(s)):
        if max(abs(x[i] - x[i - 1]) for x in shifts) * 1e3 > jump_MHz:
            ok = i
            break
    return np.asarray(etas)[:ok], (w01_static_GHz + s[:ok]) / n
