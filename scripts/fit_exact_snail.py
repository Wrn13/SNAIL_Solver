"""Fit the exact SNAIL coupler to the device and write a device file for it.

Only w_s = 4.7 GHz, g3 = 60 MHz and "at the Kerr-free point" are known; E_J, E_C and
the junction ratio alpha are not. N = 3, M = 1 (three large junctions, one small). For
a chosen alpha:

  1. phi_e at the leading-order Kerr-free point (c_4 = 5 c_3^2 / 3 c_2);
  2. (phi_zpf, E_J, E_C) so that the linear mode is w_s and g3 matches (sign included);
  3. phi_e refined so the DRESSED coupler of the full exact model (qubits A, B with their
     lambda participations, every order of the potential, LEVELS coupler levels) has
     zero self-Kerr K = E(00,2) - 2 E(00,1) + E(00,0), refitting step 2 at each phi_e;

and writes OUT/device.json: the base device (leak_sweep.DEVICE) with an ``exact_snail``
block, which leak_sweep.py and anything else built on it then solve exactly. alpha is a
free choice; with no stray inductance alpha ~ 0.15 gives E_J ~ 80 GHz, E_C ~ 150 MHz,
close to the SNAIL of Baskov et al. (E_J = 86 GHz, E_C = 177 MHz), while alpha ~ 0.29
needs E_J ~ 4 THz.

Usage:  fit_exact_snail.py OUT [--alpha 0.15] [--levels 24] [--wp 1.6]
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
from snail_solver.exact_coupler import ExactSnailCoupler  # noqa: E402
from snail_solver.josephson_potential import (SnailPotential, fit_to_targets,  # noqa: E402
                                              kerr_free_flux_leading)
from snail_solver.zhou_coupler import TWO_PI  # noqa: E402


def built(wp, levels):
    from snail_solver.device_utils import build_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    dev, branch = L.device()
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels)
    cpl, _w, _ = build_coupler(cfg, float(nominal_t_g(cfg, 1.0)), 1.0, 0.0, None, None,
                               chirp_coeffs_GHz=[])
    return dev, cpl


def dressed_kerr(cpl):
    """(K, w01) of the dressed coupler, GHz."""
    vals, vecs = np.linalg.eigh(cpl.static_hamiltonian())
    E = []
    for n in range(3):
        k = int(np.argmax(np.abs(vecs[cpl.fock_index([0, 0, n]), :]) ** 2))
        E.append(vals[k] / TWO_PI)
    return E[2] - 2 * E[1] + E[0], E[1] - E[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--levels", type=int, default=24)
    ap.add_argument("--wp", type=float, default=1.6, help="w_p for w_b = w_a + w_p")
    a = ap.parse_args()
    dev, zc = built(a.wp, a.levels)
    w_s, g3 = float(dev["coupler_freq_GHz"]), float(dev["g3_GHz"])

    def model(phi_e):
        p = fit_to_targets(SnailPotential(a.alpha, phi_e), w_s, g3)
        return p, ExactSnailCoupler.from_zhou(zc, p)

    pe0 = kerr_free_flux_leading(a.alpha)
    k0, w0 = dressed_kerr(model(pe0)[1])
    print(f"alpha={a.alpha}: leading-order Kerr-free Phi/Phi0 = {pe0 / TWO_PI:.5f}; "
          f"full model there: K = {1e3 * k0:+.3f} MHz, w01 = {w0:.4f} GHz", flush=True)
    f = lambda pe: dressed_kerr(model(pe)[1])[0]
    lo, hi = pe0 * 0.97, pe0 * 1.03
    while np.sign(f(lo)) == np.sign(f(hi)):
        lo, hi = lo * 0.98, hi * 1.02
    pe = brentq(f, lo, hi, xtol=1e-9)
    p, cpl = model(pe)
    k, w01 = dressed_kerr(cpl)
    g = p.g_n(8)
    print(f"dressed Kerr-free: Phi/Phi0 = {abs(p.potential.phi_e) / TWO_PI:.5f} "
          f"(K = {1e3 * k:+.4f} MHz, w01 = {w01:.4f} GHz); phi_zpf = {p.phi_zpf:.4f}, "
          f"E_J = {p.E_J_GHz:.2f} GHz, E_C = {1e3 * p.E_C_GHz:.1f} MHz", flush=True)
    print("  equivalent g_n (MHz): " + ", ".join(f"g{n} = {1e3 * v:+.4g}" for n, v in g.items()))
    os.makedirs(a.out, exist_ok=True)
    base = json.load(open(L.DEVICE))
    base["device"]["exact_snail"] = dict(p.as_dict(), fit_levels=a.levels, fit_wp_GHz=a.wp,
                                         dressed_kerr_MHz=1e3 * k, dressed_w01_GHz=w01,
                                         g_n_MHz={str(n): 1e3 * v for n, v in g.items()})
    base["device"]["g4_GHz"] = 0.0               # the potential carries every order
    base["note"] = (f"{L.DEVICE} solved with the exact SNAIL potential "
                    f"(scripts/fit_exact_snail.py --alpha {a.alpha})")
    path = os.path.join(a.out, "device.json")
    json.dump(base, open(path, "w"), indent=1)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
