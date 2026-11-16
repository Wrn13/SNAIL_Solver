r"""
transmon_quartic_coupler.py
===========================

A SNAIL-coupled pair of transmons whose Hamiltonian is written down term by term:

.. math::

    H(t) = g_3\,\Phi_S(t)^3 \;+\; g_4\,\Phi_S(t)^4 \;+\; \sum_i \frac{\alpha_i}{12}\,\Phi_i(t)^4

in the interaction picture of :math:`H_\mathrm{lin} = \sum_k \omega_k\, a_k^\dagger a_k`
(every operator carries its own rotating phase).

Where each piece comes from
---------------------------
**Modes.** a_k (k = 0 .. n-1) are the DRESSED normal modes of the linear circuit: qubit A,
qubit B, the coupler s (index ``coupler_index``), optionally a spectator. In the interaction
picture a_k -> a_k e^{-i w_k t}.

**Hybridization.** Linear coupling g_is mixes each transmon into the coupler with
lambda_i = g_is / Delta_is. The normal-mode rotation, to first order in lambda, writes the
junction fluxes (each in units of its mode's zero-point flux) as

    SNAIL junction:       Phi_S = s + sum_i lambda_i a_i                      + h.c.
    transmon i junction:  Phi_i = a_i - lambda_i s  (+ sum_j c_ij a_j)          + h.c.

The minus sign is what makes the rotation orthogonal. c_ij, a second-order qubit-qubit
admixture, defaults to 0.

**Pump.** The charge pump displaces the dressed coupler, s -> s + eta_p(t) e^{-i w_p t}
(Zhou Eq. 50), so it enters each flux with that flux's coupler weight: +1 in Phi_S and
-lambda_i in Phi_i.

**Nonlinear potentials.** Each junction's potential expanded about its operating point:

* SNAIL: g3 Phi_S^3 + g4 Phi_S^4. g3 and g4 are measured (g4 = 3.54 MHz is the Kerr-free
  point of this device).
* transmon: -E_J cos(phi) has the quartic term -E_J phi^4 / 24. With
  phi = phi_zpf Phi_i and phi_zpf^4 = 2 E_C / E_J it becomes -(E_C/12) Phi_i^4
  = (alpha_i/12) Phi_i^4, where alpha_i = -E_C,i. (The quadratic term is part of H_lin.)

**Exact powers in a truncated space.** Products of truncated ladder operators are wrong even
far below the cutoff: with 3 transmon levels <1|(a + a^dag)^4|1> comes out 9 instead of 15,
because the path through |3> is cut. Every power is therefore built with ``pad`` (default 2)
extra levels per mode and then projected back. For power <= 4 that makes every matrix element
between kept states exact. ``pad=0`` reproduces ZhouCoupler's truncated products.

**Nothing else is added or dropped.** There is no RWA and no separate (alpha/2) n(n-1).
The transmon Kerr, the counter-rotating terms, the pumped Stark shifts, the cross-Kerrs and
every multi-wave-mixing process all come out of the three powers above.

**One bookkeeping choice: the frame frequencies.** The quartic terms also shift each mode's
frequency at first order. For example, (alpha/12)(a + a^dag)^4 contains alpha a^dag a. If
the input ``mode_freqs_GHz`` are MEASURED frequencies, the frame (linear) frequencies are

    w_lin,k = w_meas,k - delta_k,   delta_k = <1_k| V_static |1_k> - <0| V_static |0>

where V_static is the pump-free, time-averaged (zero-carrier) part of the chosen terms. That
is first-order perturbation theory, computed from the same expansion. ``renormalize``
chooses the terms:

* "transmon" (default) corrects only the transmon terms. This matches ZhouCoupler, whose
  input frequencies are the measured ones with the transmon Kerr written separately.
* "all" also corrects the SNAIL's 12 g4 shifts.
* "none" means the input frequencies ARE w_lin.

The shifts are kept in ``frequency_shift_GHz``; ``describe()`` prints everything.

Interface
---------
``expand_terms_symbolic``, ``frequency_vector``, ``_subspace_indices`` and ``_anharm_op``
are what ``jax_engine.build_engine`` reads, so the GPU solver runs this unchanged.
``to_qutip_hamiltonian`` and ``propagator_columns`` give the QuTiP reference.
``hamiltonian_matrix(t)`` is the literal dense evaluation of the formula (the test oracle).
``static_hamiltonian()`` is the lab-frame zero-pump H used for dressed computational states.
:meth:`from_zhou` builds one from a configured ZhouCoupler (device file, pump
normalization, envelope); it reads only that coupler's numbers and pump tones.

Validated in tests/test_transmon_quartic_coupler.py.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

TWO_PI = 2.0 * np.pi

# term_groups() depends only on the structure (dims, pad, fluxes, terms, number of tones), not
# on any frequency, so it is shared by every coupler with the same structure (a w_p sweep).
_GROUP_CACHE: Dict[Tuple, Dict] = {}


@dataclass(frozen=True)
class Flux:
    """A junction flux: Phi = sum_k w_k (a_k e^{-i w_k t} + h.c.)
    + w_pump sum_p (eta_p e^{-i w_p t} + c.c.)."""
    name: str
    modes: Dict[int, float]
    pump: float


@dataclass(frozen=True)
class Term:
    """One term of H: coefficient (rad/ns) * Phi_flux^power."""
    label: str
    coefficient: float
    flux: str
    power: int
    source: str          # "snail" or "transmon" (used by the frame renormalization)


@dataclass
class _Letter:
    """One operator of a flux: weight * op * e^{-i (carrier . w) t} [* eta or conj(eta)]."""
    op: Any                                   # csr matrix
    carrier: np.ndarray                       # integer row over [w_0 .. w_{n-1}, w_p0 ..]
    weight: float
    pump: Optional[Tuple[int, bool]] = None   # (tone, conjugated)


class TransmonQuarticCoupler:
    """H(t) = g3 Phi_S^3 + g4 Phi_S^4 + sum_i (alpha_i/12) Phi_i^4 (see module docstring).

    Parameters
    ----------
    mode_freqs_GHz : sequence of float
        Dressed mode frequencies, coupler included (measured, unless renormalize="none").
    coupler_index : int
    participations : dict[int, float]
        lambda_i of each non-coupler mode in the coupler.
    g3_GHz, g4_GHz : float
        SNAIL nonlinearities.
    anharmonicities_GHz : dict[int, float]
        alpha_i of each transmon; each gets its own (alpha_i/12) Phi_i^4 term.
    levels : int or sequence of int
    cross_participations : dict[(i, j), float], optional
        c_ij, the weight of mode j in transmon i's flux. Default: none.
    renormalize : {"transmon", "all", "none"}
    pad : int, default 2
        Extra levels per mode used while forming the powers (then projected away); 2 makes
        powers <= 4 exact on the kept states, 0 truncates first (as ZhouCoupler).
    """

    def __init__(self, mode_freqs_GHz: Sequence[float], coupler_index: int,
                 participations: Dict[int, float], g3_GHz: float, g4_GHz: float,
                 anharmonicities_GHz: Dict[int, float], levels: Any = 3,
                 cross_participations: Optional[Dict[Tuple[int, int], float]] = None,
                 renormalize: str = "transmon", pad: int = 2) -> None:
        self.omega_meas = np.asarray(mode_freqs_GHz, dtype=float) * TWO_PI
        self.n_modes = self.omega_meas.size
        self.coupler_index = c = int(coupler_index)
        self.dims = ([int(levels)] * self.n_modes if np.isscalar(levels)
                     else [int(d) for d in levels])
        self.dim = int(np.prod(self.dims))
        self.participation = np.zeros(self.n_modes)
        self.participation[c] = 1.0
        for k, v in participations.items():
            self.participation[int(k)] = float(v)
        self.anharm = np.zeros(self.n_modes)
        for k, v in anharmonicities_GHz.items():
            self.anharm[int(k)] = float(v) * TWO_PI
        self.g3, self.g4 = float(g3_GHz) * TWO_PI, float(g4_GHz) * TWO_PI
        if renormalize not in ("transmon", "all", "none"):
            raise ValueError("renormalize must be 'transmon', 'all' or 'none'")
        self.renormalize = renormalize

        self._cross = {(int(i), int(j)): float(v)
                       for (i, j), v in (cross_participations or {}).items()}
        self.transmons = [i for i in range(self.n_modes) if i != c and self.anharm[i] != 0.0]

        # ---- THE MODEL (the three definitions below are the whole physics) -------------
        self.fluxes: Dict[str, Flux] = {"S": self.snail_flux()}
        for i in self.transmons:
            self.fluxes[str(i)] = self.transmon_flux(i)
        self.terms: List[Term] = self.hamiltonian_terms()

        # ---- solver bookkeeping: operators --------------------------------------------
        # kept space (dims) and the padded space the powers are formed in (dims + pad)
        self.pad = int(pad)
        self._pdims = [d + self.pad for d in self.dims]
        self._pdim = int(np.prod(self._pdims))
        occ = np.array(np.unravel_index(np.arange(self.dim), self.dims)).T
        self._keep = np.ravel_multi_index(tuple(occ.T), self._pdims)      # kept states, padded index
        self._pa = [sp.csr_matrix(self._embed_in(np.diag(np.sqrt(np.arange(1, d)), 1), k,
                                                 self._pdims)) for k, d in enumerate(self._pdims)]
        self.a_ops = [self._embed(np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex), k)
                      for k, d in enumerate(self.dims)]
        self.ad_ops = [a.conj().T for a in self.a_ops]
        self.identity = np.eye(self.dim, dtype=complex)
        # jax_engine adds _anharm_op at every step; the transmon Kerr is already inside
        # (alpha/12) Phi_i^4, so here it is zero by construction
        self._anharm_op = np.zeros((self.dim, self.dim), dtype=complex)
        self._pump_tones: List[Any] = []
        self._cache: Dict[int, Dict] = {}
        self._set_frame()

    # =========================================================================================
    # THE MODEL
    # =========================================================================================
    def snail_flux(self) -> Flux:
        """X_S, the SNAIL junction flux in the dressed modes (Zhou Eq. 56):

            X_S = s + lambda_A a_A + lambda_B a_B + eta + h.c.

        weight 1 on the coupler s, lambda_i on each mode that hybridizes into it, and the pump
        displacement eta (which lives on the dressed coupler) with weight +1."""
        c, lam = self.coupler_index, self.participation
        modes = {c: 1.0}                                         # + s
        for k in range(self.n_modes):
            if k != c and lam[k] != 0.0:
                modes[k] = float(lam[k])                         # + lambda_k a_k
        return Flux("Phi_S", modes, pump=+1.0)                   # + eta

    def transmon_flux(self, i: int) -> Flux:
        """X_i, transmon i's junction flux in the same dressed modes (orthogonal rotation):

            X_i = a_i - lambda_i s - lambda_i eta (+ sum_j c_ij a_j) + h.c.

        weight 1 on its own mode, -lambda_i on the coupler and therefore on the pump, and the
        optional second-order admixture c_ij of another mode j."""
        c, lam = self.coupler_index, self.participation
        modes = {i: 1.0,                                         # + a_i
                 c: -float(lam[i])}                              # - lambda_i s
        for (a, b), v in self._cross.items():
            if a == i:
                if b in (i, c):
                    raise ValueError("cross_participations name OTHER non-coupler modes")
                modes[b] = v                                     # + c_ij a_j
        return Flux(f"Phi_{i}", modes, pump=-float(lam[i]))      # - lambda_i eta

    def hamiltonian_terms(self) -> List[Term]:
        """H = g3 X_S^3 + g4 X_S^4 + sum_i (alpha_i / 12) X_i^4."""
        terms = [Term("g3 Phi_S^3", self.g3, "S", 3, "snail"),
                 Term("g4 Phi_S^4", self.g4, "S", 4, "snail")]
        for i in self.transmons:
            terms.append(Term(f"alpha_{i}/12 Phi_{i}^4", self.anharm[i] / 12.0, str(i), 4,
                              "transmon"))
        return [t for t in terms if t.coefficient != 0.0]

    # =========================================================================================
    # SOLVER BOOKKEEPING (turns the fluxes and terms above into operators; no physics added)
    # =========================================================================================

    # -- small helpers -----------------------------------------------------------------
    def _embed(self, op: np.ndarray, mode: int) -> np.ndarray:
        return self._embed_in(op, mode, self.dims)

    @staticmethod
    def _embed_in(op: np.ndarray, mode: int, dims: Sequence[int]) -> np.ndarray:
        out = np.ones((1, 1), dtype=complex)
        for k, d in enumerate(dims):
            out = np.kron(out, np.asarray(op, dtype=complex) if k == mode
                          else np.eye(d, dtype=complex))
        return out

    def _project(self, op: Any) -> Any:
        """Padded-space operator -> kept space."""
        return op.tocsr()[self._keep][:, self._keep]

    def fock_index(self, occ: Sequence[int]) -> int:
        idx = 0
        for n, d in zip(occ, self.dims):
            if not 0 <= int(n) < d:
                raise ValueError("occupation out of range")
            idx = idx * d + int(n)
        return idx

    def decode_index(self, index: int) -> List[int]:
        return [int(x) for x in np.unravel_index(int(index), self.dims)]

    def _subspace_indices(self, a: int, b: int) -> List[int]:
        out = []
        for na, nb in ((0, 0), (0, 1), (1, 0), (1, 1)):
            occ = [0] * self.n_modes
            occ[a], occ[b] = na, nb
            out.append(self.fock_index(occ))
        return out

    # -- pump --------------------------------------------------------------------------
    def set_pump(self, tones) -> None:
        tones = list(tones) if isinstance(tones, (list, tuple)) else [tones]
        for t in tones:
            if t.drag_channels_resolved() or t.is_legacy_drag:
                raise NotImplementedError("DRAG pulses are not implemented here")
        self._pump_tones = tones
        self._set_frame()

    def eta(self, tone_index: int, t: Any, xp: Any = np) -> Any:
        """eta_p(t) = prefactor * envelope(t) * e^{-i chirp phase(t)} * e^{i phi_p}; the
        prefactor is 1 for an eta-valued envelope, else 2 w_p / (w_p^2 - w_s^2) (Zhou Eq. 50)."""
        tone = self._pump_tones[tone_index]
        w_p, w_s = tone.w_p_GHz * TWO_PI, self.omega_meas[self.coupler_index]
        pref = 1.0 if tone.is_eta else 2 * w_p / (w_p ** 2 - w_s ** 2)
        a = tone.envelope.value_at(t, xp)
        if tone.chirp is not None:
            a = a * xp.exp(-1j * tone.chirp.phase(t, xp))
        return pref * a * xp.exp(1j * tone.phi_p)

    # -- letters and the expansion ----------------------------------------------------------
    def _letters(self, flux: Flux) -> List[_Letter]:
        nf = self.n_modes + len(self._pump_tones)
        out = []
        for k, w in flux.modes.items():
            if w == 0.0:
                continue
            row = np.zeros(nf, dtype=np.int64)
            row[k] = 1
            out.append(_Letter(self._pa[k], row, w))                     # a_k e^{-i w_k t}
            out.append(_Letter(self._pa[k].T.conj().tocsr(), -row, w))   # a_k^dag e^{+i w_k t}
        if flux.pump != 0.0:
            eye = sp.identity(self._pdim, dtype="complex128", format="csr")
            for p in range(len(self._pump_tones)):
                row = np.zeros(nf, dtype=np.int64)
                row[self.n_modes + p] = 1
                out.append(_Letter(eye, row, flux.pump, (p, False)))     # eta e^{-i w_p t}
                out.append(_Letter(eye, -row, flux.pump, (p, True)))     # eta* e^{+i w_p t}
        return out

    def term_groups(self) -> Dict[str, Dict]:
        """For each Term: {(carrier row, pump signature): operator}. This is coefficient *
        flux^power multiplied out letter by letter (in the padded space, then projected to
        the kept states) and grouped by how it rotates. It does not depend on frequencies,
        so it is cached per number of pump tones."""
        nt = len(self._pump_tones)
        if nt in self._cache:
            return self._cache[nt]
        skey = (tuple(self.dims), self.pad, nt,
                tuple((f.name, tuple(sorted(f.modes.items())), f.pump)
                      for f in self.fluxes.values()),
                tuple((t.label, t.coefficient, t.flux, t.power) for t in self.terms))
        if skey in _GROUP_CACHE:
            self._cache[nt] = _GROUP_CACHE[skey]
            return self._cache[nt]
        out: Dict[str, Dict] = {}
        for term in self.terms:
            letters = self._letters(self.fluxes[term.flux])
            groups: Dict[Tuple, Any] = {}
            for combo in itertools.product(letters, repeat=term.power):
                op, amp = combo[0].op, combo[0].weight
                for L in combo[1:]:
                    op = op @ L.op
                    amp *= L.weight
                sig = tuple(sorted(L.pump for L in combo if L.pump is not None))
                carrier = np.sum([L.carrier for L in combo], axis=0)
                key = (tuple(int(v) for v in carrier), sig)
                contrib = (term.coefficient * amp) * op
                groups[key] = groups[key] + contrib if key in groups else contrib
            tol = 1e-13 * abs(term.coefficient)      # cancellations leave rounding residue
            for key in list(groups):
                g = self._project(groups[key])
                g.data[np.abs(g.data) < tol] = 0.0
                g.eliminate_zeros()
                if g.nnz:
                    groups[key] = g
                else:
                    del groups[key]
            out[term.label] = groups
        self._cache[nt] = _GROUP_CACHE[skey] = out
        return out

    # -- frame frequencies: the measured ones minus their first-order shifts -----------------
    def _set_frame(self) -> None:
        zero = (tuple([0] * (self.n_modes + len(self._pump_tones))), ())
        shift = np.zeros(self.n_modes)
        if self.renormalize != "none":
            vac = self.fock_index([0] * self.n_modes)
            for term in self.terms:
                if self.renormalize == "transmon" and term.source != "transmon":
                    continue
                g = self.term_groups()[term.label].get(zero)
                if g is None:
                    continue
                D = np.real(g.diagonal())
                for k in range(self.n_modes):
                    if self.dims[k] > 1:
                        e = [0] * self.n_modes
                        e[k] = 1
                        shift[k] += D[self.fock_index(e)] - D[vac]
        self.frequency_shift_GHz = shift / TWO_PI
        self.omega = self.omega_meas - shift        # frame (linear) frequencies, rad/ns

    def frequency_vector(self) -> np.ndarray:
        """[w_0 .. w_{n-1}, w_p0 ..] (rad/ns), paired with the integer carrier rows."""
        return np.concatenate([self.omega, [t.w_p_GHz * TWO_PI for t in self._pump_tones]])

    # -- views of H ----------------------------------------------------------------------
    def expand_terms_symbolic(self) -> Dict[str, Any]:
        """Every group of every term, as jax_engine's COO stack:
        H(t) = sum_j e^{-i (M_j . w) t} prod_p eta_p^{n_pos} conj(eta_p)^{n_neg} O_j.
        ``labels[j]`` names the Term each group came from."""
        nt = len(self._pump_tones)
        M, npos, nneg, sigs, labels = [], [], [], [], []
        term, row, col, val = [], [], [], []
        j = 0
        for label, groups in self.term_groups().items():
            for (carrier, sig), op in groups.items():
                coo = op.tocoo()
                M.append(np.asarray(carrier, dtype=np.int64))
                p = np.zeros(nt, dtype=np.int64)
                q = np.zeros(nt, dtype=np.int64)
                for tone, conj in sig:
                    (q if conj else p)[tone] += 1
                npos.append(p)
                nneg.append(q)
                sigs.append(sig)
                labels.append(label)
                term.append(np.full(coo.nnz, j, dtype=np.int64))
                row.append(coo.row.astype(np.int64))
                col.append(coo.col.astype(np.int64))
                val.append(coo.data.astype(complex))
                j += 1
        return {"M": np.array(M, dtype=np.int64).reshape(j, self.n_modes + nt),
                "n_pos": np.array(npos, dtype=np.int64).reshape(j, nt),
                "n_neg": np.array(nneg, dtype=np.int64).reshape(j, nt),
                "term": np.concatenate(term), "row": np.concatenate(row),
                "col": np.concatenate(col), "val": np.concatenate(val), "dim": self.dim,
                "n_terms": j, "n_tones": nt, "signatures": sigs, "labels": labels}

    def flux_matrix(self, name: str, t: float) -> np.ndarray:
        """Phi(t) on the PADDED space, dense, straight from its definition (no grouping)."""
        f = self.fluxes[name]
        X = np.zeros((self._pdim, self._pdim), dtype=complex)
        for k, w in f.modes.items():
            X = X + w * self._pa[k].toarray() * np.exp(-1j * self.omega[k] * t)
        for p, tone in enumerate(self._pump_tones):
            X = X + (f.pump * self.eta(p, t) * np.exp(-1j * tone.w_p_GHz * TWO_PI * t)
                     * np.eye(self._pdim))
        return X + X.conj().T

    def hamiltonian_matrix(self, t: float) -> np.ndarray:
        """H(t) = sum_terms coefficient * Phi(t)^power, dense and literal (the reference):
        powers in the padded space, then projected to the kept states."""
        H = np.zeros((self._pdim, self._pdim), dtype=complex)
        for term in self.terms:
            H = H + term.coefficient * np.linalg.matrix_power(
                self.flux_matrix(term.flux, t), term.power)
        return H[np.ix_(self._keep, self._keep)]

    def static_hamiltonian(self) -> np.ndarray:
        """Lab frame, no pump: sum_k w_k n_k + sum_terms coefficient * Phi^power with the
        carriers dropped (the pump-free groups only)."""
        H = sum(self.omega[k] * (self.ad_ops[k] @ self.a_ops[k]) for k in range(self.n_modes))
        for groups in self.term_groups().values():
            for (_, sig), op in groups.items():
                if not sig:
                    H = H + op.toarray()
        return np.asarray(H, dtype=complex)

    def to_qutip_hamiltonian(self) -> Any:
        """QuTiP QobjEvo [[O_j, c_j(t)], ...] over the same groups."""
        import qutip as qt
        fv = self.frequency_vector()
        dims = [self.dims, self.dims]
        H: List[Any] = []
        # one eta evaluation per (tone, t), shared by every term's coefficient
        cache: Dict[int, Tuple[float, complex]] = {}

        def eta_of(tone: int, t: float) -> complex:
            hit = cache.get(tone)
            if hit is None or hit[0] != t:
                hit = cache[tone] = (t, complex(self.eta(tone, t)))
            return hit[1]
        for groups in self.term_groups().values():
            for (carrier, sig), op in groups.items():
                Om = float(np.asarray(carrier) @ fv)
                q = qt.Qobj(op, dims=dims)
                if not sig and abs(Om) < 1e-12:
                    H.append(q)
                    continue

                def coeff(t, Om=Om, sig=sig, **kw):
                    v = complex(np.exp(-1j * Om * t))
                    for tone, conj in sig:
                        e = eta_of(tone, t)
                        v *= e.conjugate() if conj else e
                    return v
                H.append([q, coeff])
        return qt.QobjEvo(H)

    def propagator_columns(self, a: int, b: int, t_g: float, atol: float = 1e-10,
                           rtol: float = 1e-8, nsteps: int = 500000) -> np.ndarray:
        """4x4 block on |00>, |01>, |10>, |11> of (a, b) by QuTiP sesolve (the reference)."""
        import qutip as qt
        H = self.to_qutip_hamiltonian()
        idx = self._subspace_indices(a, b)
        U = np.zeros((4, 4), dtype=complex)
        opts = {"atol": atol, "rtol": rtol, "nsteps": nsteps}
        for col, i in enumerate(idx):
            psi = qt.basis(self.dims, self.decode_index(i))
            out = qt.sesolve(H, psi, [0.0, t_g], options=opts).states[-1].full().ravel()
            U[:, col] = out[idx]
        return U

    # -- construction from a configured ZhouCoupler ----------------------------------------
    @classmethod
    def from_zhou(cls, cpl, cross_participations=None, renormalize: str = "transmon",
                  pad: int = 2) -> "TransmonQuarticCoupler":
        """Read the numbers (frequencies, participations, g3/g4, alphas, levels) and the
        pump tones of a built ZhouCoupler (e.g. device_utils.build_coupler)."""
        extra = set(cpl.g_n) - {3, 4}
        if extra:
            raise ValueError(f"only g3 and g4 are supported, got g_{sorted(extra)}")
        c = cpl.coupler_index
        new = cls(cpl.omega / TWO_PI, c,
                  {k: cpl.participation[k] for k in range(cpl.n_modes) if k != c},
                  cpl.g_n.get(3, 0.0) / TWO_PI, cpl.g_n.get(4, 0.0) / TWO_PI,
                  {k: cpl.anharm[k] / TWO_PI for k in range(cpl.n_modes)
                   if cpl.anharm[k] != 0.0},
                  levels=list(cpl.dims), cross_participations=cross_participations,
                  renormalize=renormalize, pad=pad)
        new.set_pump(list(cpl._pump_tones))
        return new

    def describe(self) -> str:
        """The Hamiltonian as configured: the terms, each flux, and the frame shifts."""
        L = ["H(t) = " + " + ".join(t.label for t in self.terms)]
        for f in self.fluxes.values():
            parts = [f"{w:+.4g} a_{k}" for k, w in f.modes.items()] + [f"{f.pump:+.4g} eta"]
            L.append(f"  {f.name} = " + " ".join(parts) + " + h.c.")
        L.append("  frame shift w_meas - w_lin (MHz): "
                 + ", ".join(f"{1e3 * s:+.3f}" for s in self.frequency_shift_GHz)
                 + f"  [renormalize={self.renormalize}, pad={self.pad}]")
        return "\n".join(L)
