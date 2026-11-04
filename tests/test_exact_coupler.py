"""The exact SNAIL coupler (snail_solver.exact_coupler) against two references:
the Taylor ZhouCoupler summed to high order, and a direct diagonalization of the
single-phase circuit 4 E_C n^2 + E_J U(phi)."""
import numpy as np
import pytest

from snail_solver.exact_coupler import ExactSnailCoupler
from snail_solver.josephson_potential import (SnailPotential, fit_to_targets,
                                              kerr_free_flux_leading)
from snail_solver.zhou_coupler import TWO_PI, ConstantPulse, PumpTone, ZhouCoupler

W_S, G3, ALPHA = 4.7, 0.06, 0.15


@pytest.fixture(scope="module")
def params():
    return fit_to_targets(SnailPotential(ALPHA, kerr_free_flux_leading(ALPHA)), W_S, G3)


def _zhou(g_n, levels, w_p=1.6, eta=0.0):
    cpl = ZhouCoupler([3.5, 3.5 + w_p, W_S], 2, {0: 0.1, 1: 0.1}, g_n, levels=levels,
                      anharmonicities_GHz={0: -0.12, 1: -0.12})
    cpl.set_pump(PumpTone(w_p_GHz=w_p, envelope=ConstantPulse(amp=eta, t_g=100.0),
                          is_eta=True))
    return cpl


def test_derivatives_match_finite_differences():
    pot = SnailPotential(0.2, 2.8)
    p0, h = pot.minimum(), 1e-3
    assert abs(pot.deriv(p0, 1)) < 1e-10
    for n in (1, 2, 3):
        fd = (pot.deriv(p0 + h, n - 1) - pot.deriv(p0 - h, n - 1)) / (2 * h)
        assert abs(fd - pot.deriv(p0, n)) < 1e-5


def test_fit_reproduces_targets(params):
    g = params.g_n(4)
    assert g[3] == pytest.approx(G3, rel=1e-10)            # sign matched by flux polarity
    assert g[4] == pytest.approx(5 * G3 ** 2 / W_S, rel=1e-8)   # leading-order Kerr-free
    c2 = params.potential.c(2)[2]
    assert np.sqrt(8 * params.E_C_GHz * params.E_J_GHz * c2) == pytest.approx(W_S)


@pytest.mark.parametrize("eta", [0.0, 0.6])
def test_pad0_equals_taylor_to_high_order(params, eta):
    """With no padding the exact model is the Taylor series of the same truncated
    operator: sum_n g_n X^n for n = 3..18 must agree, with and without drive."""
    levels = [3, 3, 6]
    taylor = _zhou(params.g_n(18), levels, eta=eta)
    exact = ExactSnailCoupler.from_zhou(_zhou({3: G3}, levels, eta=eta), params,
                                        pad=[0, 0, 0])
    for t in (0.0, 0.37, 13.1):
        Ht, He = taylor.hamiltonian_matrix(t), exact.hamiltonian_matrix(t)
        # identity parts differ by c-numbers (U(phi_0), xi^2 terms): compare traceless
        Ht = Ht - np.trace(Ht) / Ht.shape[0] * np.eye(Ht.shape[0])
        He = He - np.trace(He) / He.shape[0] * np.eye(He.shape[0])
        assert np.max(np.abs(Ht - He)) < 1e-6 * TWO_PI


def test_coupler_spectrum_matches_circuit_diagonalization(params):
    """Coupler alone (no participations): the exact model's lowest transitions equal
    those of 4 E_C n^2 + E_J U(phi) on a phase grid."""
    cpl = ZhouCoupler([3.5, 5.1, W_S], 2, {}, {3: G3}, levels=[1, 1, 14])
    ex = ExactSnailCoupler.from_zhou(cpl, params, pad=[0, 0, 20])
    E = np.sort(np.linalg.eigvalsh(ex.static_hamiltonian()))[:4] / TWO_PI
    from scipy.linalg import eigh_tridiagonal
    pot, EJ, EC = params.potential, params.E_J_GHz, params.E_C_GHz
    # second-order finite differences: error ~ (d / phi_zpf)^2 / 12 * w_s, so d must
    # be ~1e-3 phi_zpf for a 10 kHz reference
    L, n = 12 * params.phi_zpf, 24001
    phi = np.linspace(-L, L, n) + pot.minimum()
    d = phi[1] - phi[0]
    G = eigh_tridiagonal(8 * EC / d ** 2 + EJ * pot.u(phi), np.full(n - 1, -4 * EC / d ** 2),
                         select="i", select_range=(0, 3))[0]
    np.testing.assert_allclose(np.diff(E), np.diff(G), atol=2e-5)


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.3])
def test_matches_baskov_supercoefficients(params, eta):
    """Normal-ordered Fourier coefficients of the exact model's coupler Hamiltonian
    equal Baskov et al.'s closed-form SNAIL supercoefficients (Eq. A19), Pi~ =
    2 phi_zpf eta, H_p the e^{ip theta} component:

        <0|H_p|l> = C_{0l,p} sqrt(l!),   <1|H_p|1+l> = (C_{0l,p} + C_{1l,p}) sqrt((l+1)!),
        <1|H_p|1> - <0|H_p|0> = C_{10,p}                          (l >= 1; l = 0)

    C_{nl,p} is the coefficient of each DISTINCT normal-ordered operator and harmonic:
    Eq. 4's pairing (a^dag^n a^(n+l) + h.c.)(e^{ip theta} + c.c.) counts a^dag^n a^n
    twice for l = 0 and the static part twice for p = 0, so it carries 1/2 for l = 0
    and 1/2 for p = 0 (the paper's primed sum states only the l = p = 0 case; the p = 0,
    l >= 1 and l = 0, p >= 1 elements here fix the reading)."""
    from math import factorial

    from snail_solver.josephson_potential import snail_supercoefficient
    cpl = ZhouCoupler([3.5, 5.1, W_S], 2, {}, {3: G3}, levels=[1, 1, 12])
    ex = ExactSnailCoupler.from_zhou(cpl, params, pad=[0, 0, 40])
    pi_t = 2 * params.phi_zpf * eta
    n_th = 512
    th = 2 * np.pi * np.arange(n_th) / n_th
    Ms = np.array([ex._m_of(pi_t / params.phi_zpf * np.cos(x)) for x in th]) / TWO_PI
    for p in range(0, 4):
        Hp = np.tensordot(np.exp(-1j * p * th), Ms, axes=1) / n_th
        for l in range(0, 5):
            c0 = snail_supercoefficient(params, 0, l, p, pi_t)
            c1 = snail_supercoefficient(params, 1, l, p, pi_t)
            if l == 0:
                # C_{00,p} multiplies the identity only; its closed form keeps S = 2
                # constants (the 2n+l+p <= 2 substitution drops k = m = 0 alone), so
                # compare the difference, which is C_{10,p} exactly
                assert Hp[1, 1] - Hp[0, 0] == pytest.approx(c1, abs=1e-9)
                continue
            assert Hp[0, l] == pytest.approx(c0 * np.sqrt(factorial(l)), abs=1e-9)
            assert Hp[1, 1 + l] == pytest.approx((c0 + c1) * np.sqrt(factorial(l + 1)),
                                                 abs=1e-9)
