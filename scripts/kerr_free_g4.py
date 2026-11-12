"""The Kerr-free g4 of the full static Hamiltonian (qubits A, B + coupler).

A SNAIL at its Kerr-free flux point has a nonzero g4: it cancels the self-Kerr that g3
generates at second order (bare coupler, leading order: g4 = 5 g3^2 / w_s). The solver's
device files set g4 = 0, i.e. a coupler with ~ -50 MHz of Kerr. Here the static
Hamiltonian leak_sweep.py builds (H_lin + anharmonicities + sum_n g_n Xs^n, Xs the
dressed coupler coordinate with the lambda participations, every term kept) is
diagonalized and g4 is solved so that the DRESSED coupler's self-Kerr

    K = E(00,2) - 2 E(00,1) + E(00,0)          (states by largest bare-Fock overlap)

vanishes. w_b = w_a + w_p on branch "above", so K is solved at several w_p.

Leading order (bare coupler, H = w_s s^dag s + g3 X^3 + g4 X^4, X = s + s^dag): the g4 term
gives K = +12 g4 at first order, g3 gives -60 g3^2 / w_s at second order, so K = 0 at
g4 = 5 g3^2 / w_s (3.83 MHz here). The full dressed solve is needed because higher orders
and the qubits' participation move it (3.48 MHz bare coupler, 3.54 MHz with the qubits).

References:
  N. E. Frattini et al., "3-wave mixing Josephson dipole element", Appl. Phys. Lett. 110,
    222603 (2017), arXiv:1702.00869 -- the SNAIL and its Kerr-free flux point.
  V. V. Sivak et al., "Kerr-free three-wave mixing in superconducting quantum circuits",
    Phys. Rev. Applied 11, 054060 (2019), arXiv:1902.10232 -- K = 0 from cancelling the
    first-order g4 Kerr against the second-order g3 Kerr.
  A. Baskov, D. K. Weiss, S. M. Girvin, arXiv:2501.07784 -- the exact SNAIL model
    (scripts/fit_exact_snail.py), whose flux is solved for the same dressed K = 0.

Usage:  kerr_free_g4.py [--wp 0.3,1.25,1.6,1.85,2.4] [--levels 24] [--out JSON]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import leak_sweep as L  # noqa: E402


def static(wp, levels, g4):
    from snail_solver.device_utils import build_coupler
    from snail_solver.floquet import model_from_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    dev, branch = L.device()
    dev = dict(dev, g4_GHz=float(g4))
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels)
    cpl, w_p, _ = build_coupler(cfg, float(nominal_t_g(cfg, 1.0)), 1.0, 0.0, None, None,
                                chirp_coeffs_GHz=[])
    m = model_from_coupler(cpl, w_p)
    P = np.eye(m.H0.shape[0], dtype=complex)
    H = m.H0.copy()
    for k in range(1, max(m.g_n) + 1):
        P = P @ m.Xs
        H = H + m.g_n.get(k, 0.0) * P
    return cpl, H


def kerr(wp, levels, g4):
    """(K, w_01) of the dressed coupler, GHz."""
    cpl, H = static(wp, levels, g4)
    vals, vecs = np.linalg.eigh(H)
    vals = vals / (2 * np.pi)                     # rad/ns -> GHz
    E = []
    for n in range(3):
        k = int(np.argmax(np.abs(vecs[cpl.fock_index([0, 0, n]), :]) ** 2))
        E.append(vals[k])
    return E[2] - 2 * E[1] + E[0], E[1] - E[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp", default="0.3,1.25,1.6,1.85,2.4")
    ap.add_argument("--levels", type=int, default=24)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = []
    for wp in (float(x) for x in a.wp.split(",")):
        k0, w0 = kerr(wp, a.levels, 0.0)
        g = brentq(lambda g4: kerr(wp, a.levels, g4)[0], 0.0, 0.02, xtol=1e-7)
        k1, w1 = kerr(wp, a.levels, g)
        out.append(dict(w_p_GHz=wp, g4_kerr_free_GHz=g, K_g4_0_MHz=1e3 * k0,
                        w01_g4_0_GHz=w0, w01_kerr_free_GHz=w1, K_check_MHz=1e3 * k1))
        print(f"w_p={wp:.3f}: K(g4=0) = {1e3 * k0:+.2f} MHz, w01 {w0:.4f} GHz | "
              f"Kerr-free g4 = {1e3 * g:.3f} MHz, w01 {w1:.4f} GHz", flush=True)
    if a.out:
        json.dump({"levels": a.levels, "device": L.DEVICE, "points": out}, open(a.out, "w"),
                  indent=1)


if __name__ == "__main__":
    main()
