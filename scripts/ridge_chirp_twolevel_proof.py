"""Two-level checks behind the ridge-chirp derivation (docs: "Ridge-Tracked Chirp").

    .venv/bin/python scripts/ridge_chirp_twolevel_proof.py [OUT.json]

Model: the |10> <-> |01> conversion subspace in the frame rotating with the pump,

    H(t) = 1/2 D(t) sz + 1/2 Omega(t) sx,     D(t) = Delta_p(t) - shift(t),
    shift(t) = k2 eta*^2 f(u) [+ k4 eta*^4 f(u)^2],   f = |eta(u)|^2 / eta*^2,

with Omega ~ |eta| = eta* sqrt(f) normalized to area pi (full transfer), on the gate's
own envelope (sine_power m = 3, rise 0.5). Checks:

  1. chevron centre: argmax_Delta P(Delta) / (k2 eta*^2) = M2 (the Rabi-weighted mean);
  2. best constant offset (offset AND length both refitted) vs the ridge chirp vs a
     chirp built without the 1/M2 step, as the excursion x t_g grows;
  3. a quartic shift: the bias of dividing the whole ridge by M2 (exact M4/M2 needed).

Pure numpy; seconds.
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from snail_solver.stark_chirp import stark_moments
from snail_solver.tune_up import _shape_envelope

ENV = _shape_envelope("sine_power", {"m": 3, "rise_frac": 0.5})
N = 4000


def f_of_u(u):
    s = np.abs(np.asarray(ENV.value_at(np.asarray(u, dtype=float) + 1.0, np),
                          dtype=complex))
    return s ** 2


M2, M4 = stark_moments(f_of_u)
U = -1.0 + (np.arange(N) + 0.5) * (2.0 / N)          # midpoints
F = f_of_u(U)
SQ = np.sqrt(F)
SQ_AREA = SQ.sum() * (2.0 / N)                        # int sqrt(f) du


def propagate(t_g, D_of_u, area=np.pi):
    """2x2 propagator, piecewise constant on N midpoints. D in rad/ns, t_g in ns."""
    dt = t_g / N
    Om = area * SQ / (SQ_AREA * t_g / 2.0)            # int Om dt = area
    D = D_of_u(U)
    a = 0.5 * np.sqrt(Om ** 2 + D ** 2) * dt
    c, s = np.cos(a), np.sinc(a / np.pi)              # sin(a)/a
    # exp(-i (D sz + Om sx) dt / 2) = c I - i s dt/2 (D sz + Om sx)
    Ut = np.eye(2, dtype=complex)
    for k in range(N):
        hz, hx = 0.5 * D[k] * dt * s[k], 0.5 * Om[k] * dt * s[k]
        step = np.array([[c[k] - 1j * hz, -1j * hx], [-1j * hx, c[k] + 1j * hz]])
        Ut = step @ Ut
    return Ut


def transfer(Ut):
    return float(abs(Ut[1, 0]) ** 2)


def raw_fidelity(Ut):
    """Average gate fidelity to -i sx, no frame corrections."""
    V = np.array([[0, -1j], [-1j, 0]])
    return float((abs(np.trace(V.conj().T @ Ut)) ** 2 + 2) / 6)


def shift_fn(k2, k4=0.0, eta=1.0):
    return lambda u: 2 * np.pi * (k2 * eta ** 2 * f_of_u(u) + k4 * eta ** 4 * f_of_u(u) ** 2)


def chevron_centre(t_g, shift):
    """Constant pump offset (rad/ns) of maximal transfer at the nominal area."""
    r = minimize_scalar(lambda d: -transfer(propagate(t_g, lambda u: d - shift(u))),
                        bounds=(-2 * np.pi * 0.05, 2 * np.pi * 0.05), method="bounded",
                        options={"xatol": 1e-9})
    return float(r.x)


def best_constant(t_g, shift):
    """Constant offset AND pulse area (= length at fixed peak) both refitted."""
    d0 = chevron_centre(t_g, shift)
    obj = lambda p: 1.0 - transfer(propagate(t_g * p[1], lambda u: p[0] - shift(u),
                                             area=np.pi * p[1]))
    r = minimize(obj, [d0, 1.0], method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
    Ut = propagate(t_g * r.x[1], lambda u: r.x[0] - shift(u), area=np.pi * r.x[1])
    return {"offset_MHz": r.x[0] / (2 * np.pi) * 1e3, "length_scale": float(r.x[1]),
            "one_minus_P": 1.0 - transfer(Ut), "one_minus_F_raw": 1.0 - raw_fidelity(Ut)}


def chirp_from_ridge(t_g, shift, divide_by_m2=True):
    """Delta_p(u) = (ridge / M2) f(u): the ridge chirp; optionally skip the 1/M2."""
    R = chevron_centre(t_g, shift)                    # the measured ridge at eta*
    scale = R / (M2 if divide_by_m2 else 1.0)
    pump = lambda u: scale * f_of_u(u)
    if not divide_by_m2:                              # give it its best mean back
        extra = chevron_centre(t_g, lambda u: shift(u) - pump(u))
        pump = (lambda u, e=extra: scale * f_of_u(u) + e)
    Ut = propagate(t_g, lambda u: pump(u) - shift(u))
    return {"one_minus_P": 1.0 - transfer(Ut), "one_minus_F_raw": 1.0 - raw_fidelity(Ut)}


def main():
    out = {"M2": M2, "M4": M4, "envelope": "sine_power m=3 rise 0.5"}
    t_g = 100.0
    # 1. chevron centre / M2
    out["centre_over_k2"] = []
    for k2 in (0.5e-3, 2e-3, 5e-3, 10e-3):            # GHz at eta* = 1
        R = chevron_centre(t_g, shift_fn(k2)) / (2 * np.pi)
        out["centre_over_k2"].append({"k2_MHz": k2 * 1e3, "centre_MHz": R * 1e3,
                                      "ratio": R / k2})
    # 2. constant offset vs ridge chirp vs chirp without 1/M2
    out["sweep"] = []
    for k2 in (1e-3, 2e-3, 4e-3, 8e-3, 16e-3, 32e-3):
        sh = shift_fn(k2)
        row = {"k2_MHz": k2 * 1e3, "excursion_x_tg": k2 * t_g,
               "constant": best_constant(t_g, sh),
               "ridge_chirp": chirp_from_ridge(t_g, sh, True),
               "chirp_no_M2": chirp_from_ridge(t_g, sh, False)}
        out["sweep"].append(row)
    # 3. quartic bias
    out["quartic"] = []
    for k2, k4 in ((4e-3, 1e-3), (4e-3, 4e-3), (4e-3, -2e-3)):
        sh = shift_fn(k2, k4)
        out["quartic"].append({"k2_MHz": k2 * 1e3, "k4_MHz": k4 * 1e3,
                               "constant": best_constant(t_g, sh),
                               "ridge_chirp": chirp_from_ridge(t_g, sh, True)})
    s = json.dumps(out, indent=1)
    print(s)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(s)


if __name__ == "__main__":
    main()
