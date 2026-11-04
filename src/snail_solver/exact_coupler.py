"""
exact_coupler.py
================

The charge-pumped coupler of :mod:`snail_solver.zhou_coupler` with the SNAIL potential
kept EXACT instead of Taylor-expanded -- the content of Baskov, Weiss & Girvin's
supercoefficients (arXiv:2501.07784), summed to all orders by evaluating the cosines
directly.

Model
-----
``ZhouCoupler`` solves, in the interaction picture of H_lin = sum_i w_i n_i,

    H_I(t) = sum_n g_n X(t)^n + sum_i (alpha_i/2) n_i (n_i - 1),
    X(t)   = e^{i H_lin t} X_op e^{-i H_lin t} + xi(t),
    X_op   = sum_i lambda_i (a_i + a_i^dag)          (lambda = 1 on the coupler),
    xi(t)  = sum_p eta_p(t) e^{-i w_p t} + c.c.     (the displaced pump, Eq. 50).

Here sum_n g_n X^n is replaced by the nonlinear part of the potential itself,

    U_nl(phi) = U(phi_0 + phi) - U(phi_0) - (E_J c_2 / 2) phi^2,   phi = phi_zpf X(t),

(c_1 = 0 at the minimum; the quadratic part is the linear mode already in H_lin).
This is their Eq. 2 term for term, with phi_zpf (a + a^dag) -> phi_zpf X_op (their Eq.
109 for coupled modes, lambda_i = their xi_i) and Pi~ cos(w_d t + gamma) -> phi_zpf
xi(t): their Eq. 6 identifies Pi = n_zpf Pi~ e^{i gamma} = Pi~ / (2 phi_zpf) with this
code's eta, so Pi~ = 2 phi_zpf |eta|. Its normal-ordered Fourier coefficients are their
closed-form supercoefficients C_{nl,p} (Eq. A19) for every S >= 3 at once
(tests/test_exact_coupler.py::test_matches_baskov_supercoefficients). xi(t) is a c-number and a function of an operator commutes with the
H_lin conjugation, so with U/E_J = sum_j A_j cos(a_j phi + b_j):

    H_I(t) = e^{i H_lin t} M(t) e^{-i H_lin t} + anharmonicity,
    M(t)   = E_J sum_j (A_j / 2) [ e^{i theta_j} e^{i a_j phi_zpf xi(t)} O_j + h.c. ]
             - (E_J c_2 phi_zpf^2 / 2) (X_op + xi(t))^2 - U(phi_0),
    O_j    = exp(i a_j phi_zpf X_op),   theta_j = a_j phi_0 + b_j .

O_j are built ONCE (an eigen-decomposition of X_op); each time step costs two scalar
exponentials and an elementwise phase product. Nothing is truncated in the drive or in
the order of the nonlinearity; envelope, chirp and DRAG enter through eta(t) exactly as
in ``ZhouCoupler._eta``. Expanding the cosines reproduces ``ZhouCoupler`` with
g_n = E_J c_n phi_zpf^n / n! for every n >= 3 (tested).

Truncation: X_op is a sum of ladder operators, and exp(i k X_op) computed in the kept
Fock space differs from the true operator near the top level. With ``pad`` extra
levels per mode the exponentials are taken in the enlarged space and projected back
(pad = 0 reproduces the truncated Taylor model term by term).

Use :meth:`ExactSnailCoupler.from_zhou` on a coupler built by
``device_utils.build_coupler`` (pump normalized, DRAG/chirp attached), then
``to_qutip_hamiltonian`` as usual. QuTiP path only: ``expand_terms`` and the batched
``jax_engine`` do not apply. :meth:`static_hamiltonian` is the lab-frame H at zero
drive (for dressed bases).

This module only imports the shared pipeline modules; it does not change them.
"""
from __future__ import annotations

import copy
from typing import Any, Optional, Sequence

import numpy as np

from snail_solver.josephson_potential import SnailCouplerParams
from snail_solver.zhou_coupler import TWO_PI, ZhouCoupler


def _ladder(d: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)


def _x_op(dims: Sequence[int], participation: Sequence[float]) -> np.ndarray:
    """X_op = sum_i lambda_i (a_i + a_i^dag) on the mixed-radix space `dims`."""
    dims = list(dims)
    X = np.zeros((int(np.prod(dims)),) * 2, dtype=complex)
    for i, lam in enumerate(participation):
        if lam == 0.0:
            continue
        ops = [np.eye(d, dtype=complex) for d in dims]
        ops[i] = _ladder(dims[i]) + _ladder(dims[i]).T
        full = ops[0]
        for op in ops[1:]:
            full = np.kron(full, op)
        X = X + float(lam) * full
    return X


def _kept_indices(dims: Sequence[int], big: Sequence[int]) -> np.ndarray:
    """Flat indices in the enlarged space `big` of the kept Fock states of `dims`."""
    grids = np.meshgrid(*[np.arange(d) for d in dims], indexing="ij")
    return np.ravel_multi_index([g.ravel() for g in grids], tuple(big))


class ExactSnailCoupler(ZhouCoupler):
    """``ZhouCoupler`` whose nonlinearity is the exact SNAIL potential.

    Build with :meth:`from_zhou`. ``g_n`` keeps the equivalent Taylor coefficients
    (n = 3..8) for reference and for the code paths that read them (e.g. rate
    estimates); the dynamics use the potential.
    """

    @classmethod
    def from_zhou(cls, cpl: ZhouCoupler, params: SnailCouplerParams,
                  pad: Optional[Sequence[int]] = None) -> "ExactSnailCoupler":
        """A copy of the built coupler `cpl` (modes, participations, anharmonicities,
        pump tones) with its g_n replaced by the potential of `params`.

        `pad` is the extra Fock levels per mode for the operator exponentials
        (default 4 on qubits/spectators, 12 on the coupler)."""
        new = cls.__new__(cls)
        new.__dict__.update(copy.copy(cpl.__dict__))
        new._pump_tones = list(cpl._pump_tones)
        if pad is None:
            pad = [12 if i == cpl.coupler_index else 4 for i in range(cpl.n_modes)]
        new._setup_exact(params, list(pad))
        return new

    def _setup_exact(self, params: SnailCouplerParams, pad: Sequence[int]) -> None:
        if abs(params.w_s_GHz * TWO_PI - self.omega[self.coupler_index]) > 1e-6 * TWO_PI:
            raise ValueError(f"params are fitted to w_s = {params.w_s_GHz} GHz but the "
                             f"coupler mode is {self.omega[self.coupler_index] / TWO_PI} GHz")
        self.params = params
        self.pad = [int(p) for p in pad]
        pot = params.potential
        c = pot.c(2)
        E_J = params.E_J_GHz * TWO_PI                          # rad/ns
        self._E_J = E_J
        self._phi_zpf = float(params.phi_zpf)
        self._phi0 = pot.minimum()
        self._u0 = E_J * float(pot.u(self._phi0))
        self._quad = E_J * c[2] * self._phi_zpf ** 2 / 2.0     # = w_s / 2 (rad/ns)
        big = [d + p for d, p in zip(self.dims, self.pad)]
        keep = _kept_indices(self.dims, big)
        Xb = _x_op(big, self.participation)
        vals, vecs = np.linalg.eigh(Xb)
        self._X1 = Xb[np.ix_(keep, keep)]
        self._X2 = (Xb @ Xb)[np.ix_(keep, keep)]
        self._cos_terms = []
        for A, a, b in pot.terms():
            O = (vecs * np.exp(1j * a * self._phi_zpf * vals)) @ vecs.conj().T
            self._cos_terms.append((E_J * A / 2.0, a * self._phi_zpf,
                                    np.exp(1j * (a * self._phi0 + b)),
                                    np.ascontiguousarray(O[np.ix_(keep, keep)])))
        self._eps = np.real(np.diag(sum(self.omega[m] * (self.ad_ops[m] @ self.a_ops[m])
                                        for m in range(self.n_modes))))
        # equivalent Taylor coefficients, rad/ns (reference only)
        self.g_n = {n: g * TWO_PI for n, g in params.g_n(8).items()}

    # -- the exact Hamiltonian -----------------------------------------------
    def _xi(self, t: float) -> float:
        """xi(t) = sum_p eta_p(t) e^{-i w_p t} + c.c. (real)."""
        out = 0.0
        for tone in self._pump_tones:
            out += 2.0 * (self._eta(tone, t) * np.exp(-1j * tone.w_p_GHz * TWO_PI * t)).real
        return out

    def _m_of(self, xi: float) -> np.ndarray:
        """M(xi): the nonlinear part at drive displacement xi, rotating frame removed."""
        M = -self._quad * (self._X2 + 2.0 * xi * self._X1)
        for amp, k, phase, O in self._cos_terms:
            term = (amp * phase * np.exp(1j * k * xi)) * O
            M = M + term + term.conj().T
        # the c-number parts of Eq. 2's subtraction (a global phase, kept so the
        # normal-ordered coefficients are the paper's supercoefficients exactly)
        M[np.diag_indices_from(M)] -= self._u0 + self._quad * xi ** 2
        return M

    def hamiltonian_matrix(self, t: float) -> np.ndarray:
        """Exact interaction-picture H_I(t), dense, rad/ns."""
        p = np.exp(1j * self._eps * t)
        return (p[:, None] * self._m_of(self._xi(t)) * p.conj()[None, :]) + self._anharm_op

    def static_hamiltonian(self) -> np.ndarray:
        """Lab-frame H at zero drive: H_lin + anharmonicity + U_nl(phi_zpf X_op)."""
        return np.diag(self._eps).astype(complex) + self._anharm_op + self._m_of(0.0)

    def to_qutip_hamiltonian(self, cutoff_GHz: float = np.inf, sparse: bool = True) -> Any:
        """A QobjEvo evaluating :meth:`hamiltonian_matrix` at each solver time.

        `cutoff_GHz` must be inf (the exact model has no term expansion to prune)."""
        import qutip as qt
        if np.isfinite(cutoff_GHz):
            raise NotImplementedError("the exact model is not term-expanded: no cutoff")
        dims = [self.dims, self.dims]

        def H_of(t, **kwargs):
            return qt.Qobj(self.hamiltonian_matrix(float(t)), dims=dims)
        return qt.QobjEvo(H_of)

    def expand_terms(self, cutoff_GHz: float = np.inf):
        raise NotImplementedError("ExactSnailCoupler is not a polynomial in X; "
                                  "use hamiltonian_matrix / to_qutip_hamiltonian")

    def expand_terms_symbolic(self):
        raise NotImplementedError("ExactSnailCoupler is not supported by jax_engine")


def params_from_dict(d) -> SnailCouplerParams:
    """The ``SnailCouplerParams`` stored in a device file's ``exact_snail`` block
    (written by ``scripts/fit_exact_snail.py``)."""
    from snail_solver.josephson_potential import SnailPotential
    pot = SnailPotential(float(d["alpha"]), float(d["phi_e"]), int(d.get("N", 3)),
                         int(d.get("M", 1)))
    return SnailCouplerParams(pot, float(d["w_s_GHz"]), float(d["phi_zpf"]),
                              float(d["E_J_GHz"]), float(d["E_C_GHz"]))
