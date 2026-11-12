"""TransmonQuarticCoupler: H = g3 Phi_S^3 + g4 Phi_S^4 + sum_i alpha_i/12 Phi_i^4.

The grouped expansions (symbolic -> GPU engine, QuTiP) must equal the literal dense formula;
the SNAIL part must equal ZhouCoupler's; the frame renormalization must give back the
measured frequencies and transmon Kerr; the leading new couplings must have their analytic size.
"""
import numpy as np
import pytest

from snail_solver.envelope import SinePowerRamp
from snail_solver.transmon_quartic_coupler import TWO_PI, TransmonQuarticCoupler
from snail_solver.zhou_coupler import PumpTone, ZhouCoupler

LAM, ALPHA, G3, G4 = 0.1, -0.12, 0.06, 0.00354
FREQS = [3.5, 5.3, 4.7]          # A, B (= A + w_p), coupler


def pump(w_p=1.8):
    return PumpTone(w_p_GHz=w_p, envelope=SinePowerRamp(0.8, 40.0, m=3), is_eta=True)


def tqc(levels=(3, 3, 5), renormalize="transmon"):
    c = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, G3, G4, {0: ALPHA, 1: ALPHA},
                               levels=list(levels), renormalize=renormalize)
    c.set_pump(pump())
    return c


def grouped(c, t):
    """H(t) assembled from expand_terms_symbolic, the way jax_engine does it."""
    S = c.expand_terms_symbolic()
    eta = c.eta(0, t)
    coef = (np.exp(-1j * (S["M"] @ c.frequency_vector()) * t)
            * eta ** S["n_pos"][:, 0] * np.conj(eta) ** S["n_neg"][:, 0])
    H = np.zeros((c.dim, c.dim), complex)
    np.add.at(H, (S["row"], S["col"]), coef[S["term"]] * S["val"])
    return H


@pytest.mark.parametrize("t", [0.0, 7.3, 20.0, 33.1])
def test_grouped_and_qutip_equal_the_literal_formula(t):
    c = tqc()
    H = c.hamiltonian_matrix(t)                       # literal: sum coeff * Phi(t)^power
    assert np.abs(grouped(c, t) - H).max() < 1e-10 * np.abs(H).max()
    assert np.abs(c.to_qutip_hamiltonian()(t).full() - H).max() < 1e-10 * np.abs(H).max()


def test_jax_engine_builds_the_same_H():
    from snail_solver import jax_engine as J
    c = tqc()
    eng = J.build_engine(c)
    for t in (4.0, 25.0):
        Hj = J._dense_H(eng, t, eng.omega_vec0, J.pulse_params(c), np)
        assert np.abs(Hj - c.hamiltonian_matrix(t)).max() < 1e-10 * np.abs(Hj).max()


def test_snail_part_is_zhou_coupler():
    """g3 Phi_S^3 + g4 Phi_S^4 alone (alphas 0, truncate-first products: pad=0) is exactly
    ZhouCoupler's H."""
    c = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, G3, G4, {}, levels=[3, 3, 5], pad=0)
    c.set_pump(pump())
    z = ZhouCoupler(FREQS, 2, {0: LAM, 1: LAM}, {3: G3, 4: G4}, levels=[3, 3, 5])
    z.set_pump(pump())
    for t in (1.0, 19.0):
        assert np.abs(c.hamiltonian_matrix(t) - z.hamiltonian_matrix(t)).max() < 1e-10


def test_frame_gives_back_measured_frequency_and_kerr():
    """With renormalize='transmon', each transmon's own ladder in the static H is
    n w_meas + (alpha/2) n (n - 1): the (alpha/12)(a + a^dag)^4 term supplies the Kerr and
    the frame shift removes its first-order frequency shift (alpha, plus the lambda^2 part)."""
    c = tqc(levels=(4, 4, 5))
    snail_off = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, 0.0, 0.0,
                                       {0: ALPHA, 1: ALPHA}, levels=[4, 4, 5])
    snail_off.set_pump(pump())
    D = np.real(np.diag(snail_off.static_hamiltonian()))
    vac = snail_off.fock_index([0, 0, 0])
    for i in (0, 1):
        for n in range(3):                       # below the truncation edge
            occ = [0, 0, 0]
            occ[i] = n
            E = D[snail_off.fock_index(occ)] - D[vac]
            expect = n * snail_off.omega_meas[i] + 0.5 * ALPHA * TWO_PI * n * (n - 1)
            assert np.isclose(E, expect, rtol=0, atol=1e-9)
    # the shift itself: alpha (own mode) + alpha lambda^2 (coupler zero-point), per transmon;
    # the coupler gets alpha lambda^2 from each transmon (+ alpha lambda^4, negligible)
    assert np.isclose(c.frequency_shift_GHz[0], ALPHA * (1 + LAM ** 2), atol=1e-9)
    assert np.isclose(c.frequency_shift_GHz[2], 2 * ALPHA * (LAM ** 2 + LAM ** 4), atol=1e-9)


def test_padding_makes_low_levels_exact():
    """3 transmon levels: with pad=2 the own-mode ladder matches a 6-level build exactly."""
    small = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, 0.0, 0.0, {0: ALPHA},
                                   levels=[3, 2, 3])
    big = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, 0.0, 0.0, {0: ALPHA},
                                 levels=[6, 2, 6], pad=0)
    for c in (small, big):
        c.set_pump(pump())
    Ds, Db = np.diag(small.static_hamiltonian()).real, np.diag(big.static_hamiltonian()).real
    for occ in ([0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 0, 1], [2, 1, 2]):
        assert np.isclose(Ds[small.fock_index(occ)], Db[big.fock_index(occ)], atol=1e-9)


def test_leading_new_couplings():
    """Pumped Stark shift 2 alpha lambda^2 |eta|^2 n_i and qubit-coupler cross-Kerr
    2 alpha lambda^2 n_i n_s, from the transmon term alone."""
    c = TransmonQuarticCoupler(FREQS, 2, {0: LAM, 1: LAM}, 0.0, 0.0, {0: ALPHA},
                               levels=[3, 3, 4])
    c.set_pump(pump())
    G = c.term_groups()["alpha_0/12 Phi_0^4"]
    nf = c.n_modes + 1
    stark = G[(tuple([0] * nf), ((0, False), (0, True)))].diagonal()
    a1, vac = c.fock_index([1, 0, 0]), c.fock_index([0, 0, 0])
    expect = 2 * ALPHA * TWO_PI * LAM ** 2
    assert np.isclose(np.real(stark[a1] - stark[vac]), expect, rtol=1e-12)
    D = np.real(G[(tuple([0] * nf), ())].diagonal())
    f = c.fock_index
    chi = D[f([1, 0, 1])] - D[f([1, 0, 0])] - D[f([0, 0, 1])] + D[vac]
    assert np.isclose(chi, expect, rtol=1e-12)


def test_describe_names_every_term():
    s = tqc().describe()
    for part in ("g3 Phi_S^3", "g4 Phi_S^4", "alpha_0/12 Phi_0^4", "alpha_1/12 Phi_1^4",
                 "Phi_0 = +1 a_0 -0.1 a_2 -0.1 eta"):
        assert part in s
