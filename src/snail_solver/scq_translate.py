r"""
scq_translate.py
================

Translation layer between the numbers a device file holds for a transmon -- its 0->1
frequency f01 and anharmonicity alpha -- and a scqubits ``Transmon`` (EJ, EC, ng, ncut).

The circuit parameters are solved EXACTLY against scqubits' own spectrum,

    E_1 - E_0 = f01,      (E_2 - E_1) - (E_1 - E_0) = alpha,

by a 2-D root find (``scipy.optimize.root``) that starts from the asymptotic guess
EC = -alpha, EJ = (f01 - alpha)^2 / (8 EC). The asymptotic formulas only seed the
solve; nothing in the answer depends on them.

Functions
---------
``transmon_EJ_EC``       (f01, alpha) -> (EJ, EC), cached.
``make_transmon``        (f01, alpha, levels) -> a fresh ``scqubits.Transmon``.
``transmon_spectrum``    (f01, alpha, levels) -> (E_j - E_0, n_jk in the eigenbasis),
                         read-only arrays, cached; what the coupler consumes.
``transmon_summary``     a Transmon -> its f01, alpha, EJ, EC, EJ/EC, charge dispersion
                         and charge-cutoff convergence.

All energies are in GHz (frequency units, h = 1), as scqubits uses them.

Eigenvector phases
------------------
scqubits returns eigenvectors with arbitrary signs. ``transmon_spectrum`` fixes them so
that n_{j,j+1} > 0 for every j: the same physical device always gives the same matrix,
which keeps runs reproducible across processes and w_p points.
"""
from __future__ import annotations

import functools
import warnings
from typing import Any, Dict, Tuple

import numpy as np

# below this EJ/EC the charge dispersion is large enough that ng matters
EJ_EC_WARN = 20.0
# ncut convergence of E01 (GHz) above which a warning is raised
NCUT_TOL_GHZ = 1e-9
# root-find tolerance on the matched f01 and alpha (GHz)
FIT_TOL_GHZ = 1e-10


def _scq():
    """Import scqubits quietly: no progress bars, no central dispatch."""
    try:
        import scqubits as scq
    except ImportError as err:      # pragma: no cover - environment guard
        raise ImportError("scqubits is not installed: `uv pip install scqubits` "
                          "(the `scq` extra in pyproject.toml)") from err
    scq.settings.PROGRESSBAR_DISABLED = True
    scq.settings.DISPATCH_ENABLED = False
    return scq


def _levels(EJ: float, EC: float, ng: float, ncut: int, count: int) -> np.ndarray:
    scq = _scq()
    t = scq.Transmon(EJ=float(EJ), EC=float(EC), ng=float(ng), ncut=int(ncut),
                     truncated_dim=int(count))
    return np.asarray(t.eigenvals(evals_count=int(count)), dtype=float)


def _check_inputs(f01_GHz: float, alpha_GHz: float) -> None:
    if not np.isfinite(f01_GHz) or f01_GHz <= 0.0:
        raise ValueError(f"f01 must be positive, got {f01_GHz!r} GHz")
    if not np.isfinite(alpha_GHz) or alpha_GHz >= 0.0:
        raise ValueError(f"a transmon has negative anharmonicity, got alpha = "
                         f"{alpha_GHz!r} GHz")
    if -alpha_GHz >= f01_GHz / 2.0:
        raise ValueError(f"|alpha| = {-alpha_GHz:g} GHz is not small against f01 = "
                         f"{f01_GHz:g} GHz: not a transmon")


@functools.lru_cache(maxsize=4096)
def _solve_cached(f01_GHz: float, alpha_GHz: float, ng: float,
                  ncut: int) -> Tuple[float, float]:
    from scipy.optimize import root
    EC0 = -alpha_GHz
    EJ0 = (f01_GHz - alpha_GHz) ** 2 / (8.0 * EC0)

    def resid(x):
        EJ, EC = np.exp(x)                   # log-parameterized: both stay positive
        E = _levels(EJ, EC, ng, ncut, 3)
        return [E[1] - E[0] - f01_GHz, (E[2] - E[1]) - (E[1] - E[0]) - alpha_GHz]

    sol = root(resid, np.log([EJ0, EC0]), method="hybr", options={"xtol": 1e-15})
    err = float(np.max(np.abs(resid(sol.x))))
    if err > FIT_TOL_GHZ:
        raise RuntimeError(f"transmon solve did not converge for f01 = {f01_GHz} GHz, "
                           f"alpha = {alpha_GHz} GHz: residual {err:.3g} GHz "
                           f"({sol.message})")
    EJ, EC = (float(v) for v in np.exp(sol.x))
    return EJ, EC


def transmon_EJ_EC(f01_GHz: float, alpha_GHz: float, ng: float = 0.0,
                   ncut: int = 31) -> Tuple[float, float]:
    """(EJ, EC) in GHz whose scqubits spectrum has exactly this f01 and alpha.

    Raises ValueError for a non-transmon input (alpha >= 0, |alpha| >= f01/2) and
    RuntimeError if the root find does not reach ``FIT_TOL_GHZ``. Warns when
    EJ/EC < ``EJ_EC_WARN`` (charge dispersion: ng matters).
    """
    f01, alpha = float(f01_GHz), float(alpha_GHz)
    _check_inputs(f01, alpha)
    EJ, EC = _solve_cached(f01, alpha, float(ng), int(ncut))
    if EJ / EC < EJ_EC_WARN:
        warnings.warn(f"EJ/EC = {EJ / EC:.1f} < {EJ_EC_WARN:g} for f01 = {f01} GHz, "
                      f"alpha = {alpha} GHz: charge dispersion is significant and the "
                      f"result depends on ng = {ng}", stacklevel=2)
    return EJ, EC


def make_transmon(f01_GHz: float, alpha_GHz: float, levels: int = 3, ng: float = 0.0,
                  ncut: int = 31) -> Any:
    """A fresh ``scqubits.Transmon`` with this f01 and alpha, ``truncated_dim=levels``.

    The (EJ, EC) solve is cached; the returned object is new on every call, so it is
    safe to modify.
    """
    EJ, EC = transmon_EJ_EC(f01_GHz, alpha_GHz, ng=ng, ncut=ncut)
    return _scq().Transmon(EJ=EJ, EC=EC, ng=float(ng), ncut=int(ncut),
                           truncated_dim=int(levels))


@functools.lru_cache(maxsize=4096)
def _spectrum_cached(f01_GHz: float, alpha_GHz: float, levels: int, ng: float,
                     ncut: int) -> Tuple[np.ndarray, np.ndarray]:
    EJ, EC = _solve_cached(f01_GHz, alpha_GHz, ng, ncut)
    t = _scq().Transmon(EJ=EJ, EC=EC, ng=ng, ncut=ncut, truncated_dim=levels)
    evals, evecs = t.eigensys(evals_count=levels)
    order = np.argsort(evals)
    evals, evecs = np.asarray(evals)[order], np.asarray(evecs)[:, order]
    n = evecs.conj().T @ np.asarray(t.n_operator(), dtype=complex) @ evecs
    # fix signs: n_{j,j+1} > 0 (eigenvectors are real at any ng only up to a phase, so
    # fix the full phase of each successive vector from its n_{j,j+1} element)
    phases = np.ones(levels, dtype=complex)
    for j in range(levels - 1):
        z = n[j, j + 1] * np.conj(phases[j])
        if abs(z) < 1e-12:
            raise RuntimeError(f"n_{{{j},{j + 1}}} vanishes: cannot fix the phase")
        phases[j + 1] = z / abs(z)
    n = np.conj(phases)[:, None] * n * phases[None, :]
    n = 0.5 * (n + n.conj().T)                       # exact Hermiticity
    if ng == 0.0:
        n = n.real.astype(complex)                   # real symmetric at ng = 0
    E = np.asarray(evals - evals[0], dtype=float)
    E.setflags(write=False)
    n.setflags(write=False)
    return E, n


def transmon_spectrum(f01_GHz: float, alpha_GHz: float, levels: int, ng: float = 0.0,
                      ncut: int = 31) -> Tuple[np.ndarray, np.ndarray]:
    """(E_j - E_0 for j < levels [GHz], n_jk in the eigenbasis), read-only and cached.

    n is the Cooper-pair number operator (scqubits' ``n_operator``), with the phase
    convention n_{j,j+1} > 0. Its parity-forbidden elements (j - k even, j != k) are
    zero to rounding at ng = 0.
    """
    f01, alpha = float(f01_GHz), float(alpha_GHz)
    _check_inputs(f01, alpha)
    transmon_EJ_EC(f01, alpha, ng=ng, ncut=ncut)     # validation + warnings
    return _spectrum_cached(f01, alpha, int(levels), float(ng), int(ncut))


def transmon_summary(tmon: Any, ncut_check: int = 10) -> Dict[str, float]:
    """f01, alpha, EJ, EC, EJ/EC, charge dispersion and ncut convergence of a Transmon.

    ``charge_dispersion_GHz`` is E01(ng = 0.5) - E01(ng = 0). ``ncut_shift_GHz`` is the
    change of E01 when ncut grows by ``ncut_check``; a warning is raised above
    ``NCUT_TOL_GHZ``.
    """
    EJ, EC, ng, ncut = float(tmon.EJ), float(tmon.EC), float(tmon.ng), int(tmon.ncut)
    E = _levels(EJ, EC, ng, ncut, 3)
    E_half = _levels(EJ, EC, 0.5, ncut, 2)
    E_zero = _levels(EJ, EC, 0.0, ncut, 2)
    E_big = _levels(EJ, EC, ng, ncut + int(ncut_check), 2)
    f01 = E[1] - E[0]
    shift = abs((E_big[1] - E_big[0]) - f01)
    if shift > NCUT_TOL_GHZ:
        warnings.warn(f"ncut = {ncut} is not converged: E01 moves {shift:.3g} GHz at "
                      f"ncut = {ncut + ncut_check}", stacklevel=2)
    return {"f01_GHz": float(f01), "alpha_GHz": float((E[2] - E[1]) - f01),
            "EJ_GHz": EJ, "EC_GHz": EC, "EJ_over_EC": EJ / EC, "ng": ng, "ncut": ncut,
            "charge_dispersion_GHz": float((E_half[1] - E_half[0])
                                           - (E_zero[1] - E_zero[0])),
            "ncut_shift_GHz": float(shift)}
