"""
josephson_potential.py
======================

The SNAIL potential evaluated exactly, for the exact-amplitude coupler model
(:mod:`snail_solver.exact_coupler`) of

    R. Baskov, D. K. Weiss, S. M. Girvin, "Exact amplitudes of parametric processes
    in driven Josephson circuits," arXiv:2501.07784 (Phys. Rev. Applied).

A SNAIL is N large junctions in series, shunted by one small junction of ratio alpha,
threaded by the reduced DC flux phi_e = 2 pi Phi_ext / Phi_0. With M SNAILs in series and
every large junction dropping the same phase (the single-degree-of-freedom
approximation of that paper, Appendix B, Eq. 66):

    U(phi) / E_J = - M alpha cos(phi / M) - M N cos(phi / (M N) - phi_e / N)

i.e. a sum of cosines  sum_j A_j cos(a_j phi + b_j)  (their Eq. 7), which is all the
exact model needs: each term becomes a function of the dressed coupler coordinate.
alpha < 1/N keeps a single minimum phi_0 (dU/dphi = 0).

Units and the map to the Taylor model
-------------------------------------
c_n = U^(n)(phi_0) / E_J are the reduced derivatives at the minimum. The dressed
coupler phase is phi = phi_0 + phi_zpf (s + s^dag + ...), so the Taylor coefficients of
``ZhouCoupler`` (H = sum_n g_n X^n, X = s + s^dag + ...) are

    g_n = E_J c_n phi_zpf^n / n!                                  (n >= 3)

and the linear mode is  w_s = sqrt(8 E_C E_J c_2),  phi_zpf = (2 E_C / (E_J c_2))^(1/4),
so  E_J c_2 phi_zpf^2 = w_s / 2.  Given (w_s, g3) and the circuit's shape (alpha, N, M,
phi_e) this fixes the rest (:func:`fit_to_targets`):

    phi_zpf = 12 c_2 g3 / (w_s |c_3|),   E_J = w_s / (2 c_2 phi_zpf^2),
    E_C = w_s^2 / (8 E_J c_2).

The Kerr-free point to leading order is c_4 = (5/3) c_3^2 / c_2 (12 g4 = 60 g3^2/w_s),
independent of phi_zpf (:func:`kerr_free_flux_leading`); the dressed, all-orders
condition is solved on the full model by ``scripts/fit_exact_snail.py``.

Frequencies are GHz here (as in the device files); ``exact_coupler`` converts.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class SnailPotential:
    """``U/E_J`` of M SNAILs of N large junctions and ratio alpha at reduced flux phi_e."""

    alpha: float
    phi_e: float
    N: int = 3
    M: int = 1

    def terms(self) -> List[Tuple[float, float, float]]:
        """``[(A_j, a_j, b_j)]`` with ``U/E_J = sum_j A_j cos(a_j phi + b_j)``."""
        M, N = float(self.M), float(self.N)
        return [(-M * self.alpha, 1.0 / M, 0.0),
                (-M * N, 1.0 / (M * N), -self.phi_e / N)]

    def u(self, phi):
        """``U(phi)/E_J``."""
        return sum(A * np.cos(a * np.asarray(phi) + b) for A, a, b in self.terms())

    def deriv(self, phi, n: int):
        """``d^n (U/E_J) / dphi^n``: each term gives ``A a^n cos(a phi + b + n pi/2)``."""
        return sum(A * a ** n * np.cos(a * np.asarray(phi) + b + n * np.pi / 2)
                   for A, a, b in self.terms())

    def minimum(self) -> float:
        """phi_0, the global minimum (one period, 2 pi M N, scanned then refined)."""
        period = 2 * np.pi * self.M * self.N
        grid = np.linspace(-period / 2, period / 2, 4001)
        k = int(np.argmin(self.u(grid)))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
        return float(brentq(lambda p: self.deriv(p, 1), lo, hi, xtol=1e-14))

    def c(self, nmax: int = 8) -> Dict[int, float]:
        """``{n: c_n}`` at the minimum, n = 0..nmax."""
        p0 = self.minimum()
        return {n: float(self.deriv(p0, n)) for n in range(nmax + 1)}


@dataclass(frozen=True)
class SnailCouplerParams:
    """A SNAIL coupler pinned to its measured linear frequency and g3."""

    potential: SnailPotential
    w_s_GHz: float
    phi_zpf: float
    E_J_GHz: float
    E_C_GHz: float

    @property
    def phi_0(self) -> float:
        return self.potential.minimum()

    def g_n(self, nmax: int = 8) -> Dict[int, float]:
        """Taylor coefficients ``{n: g_n}`` (GHz) of the same circuit, n = 3..nmax."""
        c = self.potential.c(nmax)
        return {n: self.E_J_GHz * c[n] * self.phi_zpf ** n / factorial(n)
                for n in range(3, nmax + 1)}

    def as_dict(self) -> Dict[str, float]:
        p = self.potential
        return {"alpha": p.alpha, "phi_e": p.phi_e, "N": p.N, "M": p.M,
                "w_s_GHz": self.w_s_GHz, "phi_zpf": self.phi_zpf,
                "E_J_GHz": self.E_J_GHz, "E_C_GHz": self.E_C_GHz,
                "phi_0": self.phi_0}


def fit_to_targets(potential: SnailPotential, w_s_GHz: float,
                   g3_GHz: float) -> SnailCouplerParams:
    """The (phi_zpf, E_J, E_C) that give this potential shape the linear frequency
    w_s and the cubic coefficient g3 (see the module notes).

    The SIGN of g3 is matched by the flux polarity: U(phi; -phi_e) = U(-phi; phi_e),
    the same circuit with every odd c_n flipped. It matters -- g3 -> -g3 turns the
    exchange into its conjugate (iSWAP -> iSWAP^dag), which a virtual-Z correction
    cannot undo -- so the returned potential may carry -phi_e."""
    c = potential.c(3)
    if abs(c[3]) < 1e-12:
        raise ValueError("c_3 = 0 at this flux: no three-wave mixing to match g3 to")
    if np.sign(c[3]) != np.sign(g3_GHz):
        potential = SnailPotential(potential.alpha, -potential.phi_e, potential.N,
                                   potential.M)
        c = potential.c(3)
    if c[2] <= 0:
        raise ValueError("c_2 <= 0: not a minimum")
    phi_zpf = 12.0 * c[2] * abs(g3_GHz) / (w_s_GHz * abs(c[3]))
    E_J = w_s_GHz / (2.0 * c[2] * phi_zpf ** 2)
    E_C = w_s_GHz ** 2 / (8.0 * E_J * c[2])
    return SnailCouplerParams(potential, float(w_s_GHz), float(phi_zpf), float(E_J),
                              float(E_C))


def kerr_free_flux_leading(alpha: float, N: int = 3, M: int = 1,
                           bracket: Tuple[float, float] = (0.05, 0.95)) -> float:
    """phi_e (rad) where c_4 = (5/3) c_3^2 / c_2 -- the leading-order Kerr-free flux --
    searched over Phi_ext/Phi_0 in `bracket` (the first sign change is returned)."""
    def f(phi_e):
        c = SnailPotential(alpha, phi_e, N, M).c(4)
        return c[4] - 5.0 * c[3] ** 2 / (3.0 * c[2])
    xs = 2 * np.pi * np.linspace(*bracket, 400)
    fs = np.array([f(x) for x in xs])
    k = np.nonzero(np.sign(fs[1:]) != np.sign(fs[:-1]))[0]
    if not k.size:
        raise ValueError(f"no leading-order Kerr-free flux for alpha={alpha}, N={N}")
    i = int(k[0])
    return float(brentq(f, xs[i], xs[i + 1], xtol=1e-12))


def snail_supercoefficient(params: SnailCouplerParams, n: int, l: int, p: int,
                           pi_tilde: float) -> float:
    """Baskov, Weiss & Girvin's closed-form supercoefficient C_{nl,p} (GHz) for the
    capacitively driven array of M SNAILs -- their Eq. (A19) (``eq_app:sc_snail_arr``),
    with the substitution J_p(x) e^{-y} -> J_p(x) e^{-y} - (x/2)^p for 2n + l + p <= 2
    (their Eq. A14, the S >= 3 condition). pi_tilde is their drive amplitude
    Pi~ = 2 phi_zpf |eta| in this code's units.

    Used as an independent reference for :mod:`snail_solver.exact_coupler`, which
    evaluates the potential itself. Note: the general symmetric-circuit form, their
    Eq. (8)/(A13), carries the opposite overall sign once A = -M alpha E_J is
    substituted; (A19) agrees with c_n computed directly from U and is used here.

    Hamiltonian convention (their Eq. 4): H = w_0 a^dag a + sum' C_{nl,p}
    (a^dag^n a^(n+l) + a^dag^(n+l) a^n)(e^{ip theta} + e^{-ip theta}), with a factor 1/2
    for l = p = 0, theta = w_d t + gamma.
    """
    from scipy.special import jv
    pot = params.potential
    M, N, alpha, phi_e = pot.M, pot.N, pot.alpha, pot.phi_e
    phi0, zpf = pot.minimum(), params.phi_zpf
    q = 2 * n + l
    low = q + p <= 2

    def bessel(x, y):
        v = jv(p, x) * np.exp(-y)
        return v - (x / 2) ** p if low else v

    def bracket(arg):
        return -np.cos(arg) if (l + p) % 2 == 0 else np.sin(arg)

    pref = ((-1) ** ((q + p) // 2) * params.E_J_GHz * zpf ** q
            / (factorial(n) * factorial(n + l) * M ** (q - 1)))
    t1 = alpha * bracket(phi0 / M) * bessel(pi_tilde / M, zpf ** 2 / (2 * M ** 2))
    t2 = (bracket(phi0 / (M * N) - phi_e / N) * (1.0 / N) ** (q - 1)
          * bessel(pi_tilde / (M * N), zpf ** 2 / (2 * N ** 2 * M ** 2)))
    return float(pref * (t1 + t2))
