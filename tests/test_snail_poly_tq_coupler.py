"""SnailPolyTQCoupler: TransmonQuarticCoupler + g5 Phi_S^5 + g6 Phi_S^6."""
import numpy as np
import pytest

from snail_solver.envelope import SinePowerRamp
from snail_solver.snail_poly_tq_coupler import SnailPolyTQCoupler
from snail_solver.transmon_quartic_coupler import TransmonQuarticCoupler
from snail_solver.zhou_coupler import PumpTone

LAM, ALPHA = 0.1, -0.12
G3, G4, G5, G6 = 0.04777, 0.001797, 0.000326, 0.0000017   # the Phi = 0.5453 operating point
FREQS = [3.5, 4.8, 4.2774]                                   # A, B, coupler


def pump(w_p=1.3):
    return PumpTone(w_p_GHz=w_p, envelope=SinePowerRamp(0.8, 40.0, m=3), is_eta=True)


def poly(g5=G5, g6=G6, levels=(3, 3, 5), pad=None):
    c = SnailPolyTQCoupler(FREQS, 2, {0: LAM, 1: LAM}, G3, G4, {0: ALPHA, 1: ALPHA},
                           levels=list(levels), pad=pad, g5_GHz=g5, g6_GHz=g6)
    c.set_pump(pump())
    return c


def grouped(c, t):
    S = c.expand_terms_symbolic()
    eta = c.eta(0, t)
    coef = (np.exp(-1j * (S["M"] @ c.frequency_vector()) * t)
            * eta ** S["n_pos"][:, 0] * np.conj(eta) ** S["n_neg"][:, 0])
    H = np.zeros((c.dim, c.dim), complex)
    np.add.at(H, (S["row"], S["col"]), coef[S["term"]] * S["val"])
    return H


def test_g5_g6_zero_is_the_parent():
    p = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, G3, G4, {0: ALPHA, 1: ALPHA},
                               levels=[3, 3, 5])
    p.set_pump(pump())
    c = poly(0.0, 0.0)
    assert c.pad == 2 and [t.label for t in c.terms] == [t.label for t in p.terms]
    for t in (0.0, 13.7):
        H = p.hamiltonian_matrix(t)
        assert np.abs(c.hamiltonian_matrix(t) - H).max() < 1e-12 * np.abs(H).max()
    # the letter-by-letter expansion gives the parent's groups, key by key
    gp, gc = p.term_groups(), c.term_groups()
    assert gp.keys() == gc.keys()
    for label in gp:
        assert gp[label].keys() == gc[label].keys()
        for k in gp[label]:
            d = gp[label][k] - gc[label][k]
            assert (abs(d).max() if d.nnz else 0.0) < 1e-12 * abs(gp[label][k]).max()


@pytest.mark.parametrize("t", [0.0, 9.1, 27.4])
def test_grouped_equals_the_literal_formula(t):
    c = poly()
    assert c.pad == 3 and {"g5 Phi_S^5", "g6 Phi_S^6"} <= {t_.label for t_ in c.terms}
    H = c.hamiltonian_matrix(t)
    assert np.abs(grouped(c, t) - H).max() < 1e-10 * np.abs(H).max()


def test_jax_engine_builds_the_same_H():
    from snail_solver import jax_engine as J
    c = poly()
    eng = J.build_engine(c)
    for t in (4.0, 25.0):
        Hj = J._dense_H(eng, t, eng.omega_vec0, J.pulse_params(c), np)
        assert np.abs(Hj - c.hamiltonian_matrix(t)).max() < 1e-10 * np.abs(Hj).max()


def test_pad3_makes_sixth_power_exact():
    """Coupler-only g6 ladder: pad=3 on 4 kept levels equals an untruncated (pad=0, 10-level)
    build on those levels; pad=2 does not."""
    def ladder(levels, pad):
        c = SnailPolyTQCoupler(FREQS, 2, {0: 0.0, 1: 0.0}, 0.0, 0.0, {}, levels=levels,
                               pad=pad, g6_GHz=G6 * 1e3, renormalize="none")
        c.set_pump(pump())
        H = c.static_hamiltonian()
        return np.real([H[c.fock_index([0, 0, n]), c.fock_index([0, 0, n])] for n in range(4)])
    ref = ladder([1, 1, 10], 0)
    assert np.allclose(ladder([1, 1, 4], 3), ref, atol=1e-9)
    assert not np.allclose(ladder([1, 1, 4], 2), ref, atol=1e-9)


def test_static_kerr_matches_single_mode_diagonalization():
    """Coupler alone (no transmons): K = E2 - 2E1 + E0 of the static H equals the
    one-mode diagonalization used for the SNAIL Kerr table."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from snail_kerr_vs_flux import kerr
    w = FREQS[2] * 1e3
    K_ref, _ = kerr(w, [G3 * 1e3, G4 * 1e3, G5 * 1e3, G6 * 1e3], 40)
    c = SnailPolyTQCoupler([FREQS[2]], 0, {}, G3, G4, {}, levels=[40], pad=3,
                           g5_GHz=G5, g6_GHz=G6, renormalize="none")
    c.set_pump(pump())
    E, V = np.linalg.eigh(c.static_hamiltonian())
    idx = [int(np.argmax(np.abs(V[k, :]))) for k in range(3)]
    e = E[idx] / (2 * np.pi) * 1e3
    assert abs((e[2] - 2 * e[1] + e[0]) - K_ref) < 1e-6
