r"""
snail_poly_tq_coupler.py
========================

:class:`~snail_solver.transmon_quartic_coupler.TransmonQuarticCoupler` with the SNAIL's
higher Taylor terms added:

.. math::

    H(t) = g_3\Phi_S^3 + g_4\Phi_S^4 + g_5\Phi_S^5 + g_6\Phi_S^6 + \sum_i \frac{\alpha_i}{12}\Phi_i^4

Everything else (dressed modes, hybridized fluxes, pump displacement, the "transmon" frame
renormalization, exact powers by padding) is the parent's. The two new terms use the same
Phi_S, so the pump, the qubits' lambda admixture and every mixing process they create come
out of the expansion the same way as for g3 and g4.

Why a separate class: the parent is imported by running scans (do not edit it while they
run), and its ``from_zhou`` rejects g_n beyond 4.

Padding: a power-p product is exact on the kept states when every intermediate state it can
pass through is present, i.e. pad >= ceil(p/2) above the highest kept level. The parent's
default pad=2 covers p <= 4; with g5 or g6 nonzero the default here is pad=3.

Used by scripts/leak_sweep_snail_gpu.py (flux operating-point sweeps from a SNAIL g_n table).
Validated in tests/test_snail_poly_tq_coupler.py.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from snail_solver.transmon_quartic_coupler import TWO_PI, Term, TransmonQuarticCoupler

# unit-coefficient flux^power groups, keyed by structure only (see SnailPolyTQCoupler.term_groups)
_UNIT_CACHE: Dict[Tuple, Dict] = {}


class SnailPolyTQCoupler(TransmonQuarticCoupler):
    """TransmonQuarticCoupler + g5 Phi_S^5 + g6 Phi_S^6 (GHz, like g3_GHz/g4_GHz)."""

    def __init__(self, mode_freqs_GHz: Sequence[float], coupler_index: int,
                 participations: Dict[int, float], g3_GHz: float, g4_GHz: float,
                 anharmonicities_GHz: Dict[int, float], levels: Any = 3,
                 cross_participations: Optional[Dict[Tuple[int, int], float]] = None,
                 renormalize: str = "transmon", pad: Optional[int] = None,
                 g5_GHz: float = 0.0, g6_GHz: float = 0.0) -> None:
        # set before the parent __init__, which calls hamiltonian_terms()
        self.g5, self.g6 = float(g5_GHz) * TWO_PI, float(g6_GHz) * TWO_PI
        if pad is None:
            pad = 3 if (self.g5 != 0.0 or self.g6 != 0.0) else 2
        super().__init__(mode_freqs_GHz, coupler_index, participations, g3_GHz, g4_GHz,
                         anharmonicities_GHz, levels=levels,
                         cross_participations=cross_participations,
                         renormalize=renormalize, pad=pad)

    def hamiltonian_terms(self) -> List[Term]:
        """H = g3 X_S^3 + g4 X_S^4 + g5 X_S^5 + g6 X_S^6 + sum_i (alpha_i / 12) X_i^4."""
        terms = super().hamiltonian_terms()
        extra = [Term("g5 Phi_S^5", self.g5, "S", 5, "snail"),
                 Term("g6 Phi_S^6", self.g6, "S", 6, "snail")]
        n_snail = sum(t.source == "snail" for t in terms)
        return terms[:n_snail] + [t for t in extra if t.coefficient != 0.0] + terms[n_snail:]

    def term_groups(self) -> Dict[str, Dict]:
        """Same result as the parent (coefficient * flux^power grouped by carrier and pump
        signature, projected to the kept states), built letter by letter: after k letters
        the partial product is kept as {key: operator}, so the work scales with the number of
        distinct keys rather than (number of letters)^power. Unit-coefficient groups are cached
        per structure (dims, pad, fluxes, tones), so devices that differ only in g_n share them."""
        nt = len(self._pump_tones)
        if nt in self._cache:
            return self._cache[nt]
        out: Dict[str, Dict] = {}
        for term in self.terms:
            unit = self._unit_groups(term.flux, term.power, nt)
            out[term.label] = {k: term.coefficient * g for k, g in unit.items()}
        self._cache[nt] = out
        return out

    def _unit_groups(self, flux_name: str, power: int, nt: int) -> Dict[Tuple, Any]:
        f = self.fluxes[flux_name]
        skey = (tuple(self.dims), self.pad, nt, f.name, tuple(sorted(f.modes.items())), f.pump,
                int(power))
        hit = _UNIT_CACHE.get(skey)
        if hit is not None:
            return hit
        letters = self._letters(f)
        nf = self.n_modes + nt
        partial: Dict[Tuple, Any] = {(tuple([0] * nf), ()): None}     # None = identity
        for _ in range(int(power)):
            nxt: Dict[Tuple, Any] = {}
            for (carrier, sig), op in partial.items():
                for L in letters:
                    term_op = (L.op if op is None else op @ L.op) * L.weight
                    c2 = tuple(int(a + b) for a, b in zip(carrier, L.carrier))
                    s2 = tuple(sorted(sig + ((L.pump,) if L.pump is not None else ())))
                    k = (c2, s2)
                    nxt[k] = nxt[k] + term_op if k in nxt else term_op
            partial = nxt
        groups: Dict[Tuple, Any] = {}
        for key, op in partial.items():
            g = self._project(op)
            g.data[np.abs(g.data) < 1e-13] = 0.0        # parent: 1e-13 * |coefficient|
            g.eliminate_zeros()
            if g.nnz:
                groups[key] = g
        _UNIT_CACHE[skey] = groups
        return groups

    @classmethod
    def from_zhou_poly(cls, cpl, g5_GHz: float = 0.0, g6_GHz: float = 0.0,
                       cross_participations=None, renormalize: str = "transmon",
                       pad: Optional[int] = None) -> "SnailPolyTQCoupler":
        """As TransmonQuarticCoupler.from_zhou, with g5/g6 given here (the ZhouCoupler built
        from a device file carries only g3/g4)."""
        extra = set(cpl.g_n) - {3, 4}
        if extra:
            raise ValueError(f"pass g5/g6 as arguments, not in the ZhouCoupler (got g_{sorted(extra)})")
        c = cpl.coupler_index
        new = cls(cpl.omega / TWO_PI, c,
                  {k: cpl.participation[k] for k in range(cpl.n_modes) if k != c},
                  cpl.g_n.get(3, 0.0) / TWO_PI, cpl.g_n.get(4, 0.0) / TWO_PI,
                  {k: cpl.anharm[k] / TWO_PI for k in range(cpl.n_modes)
                   if cpl.anharm[k] != 0.0},
                  levels=list(cpl.dims), cross_participations=cross_participations,
                  renormalize=renormalize, pad=pad, g5_GHz=g5_GHz, g6_GHz=g6_GHz)
        new.set_pump(list(cpl._pump_tones))
        return new
