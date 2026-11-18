"""The chirp read off the measured Rabi ridge (snail_solver.ridge_chirp).

The ridge is smoothed only down to its own noise, keeps whatever shape it was
measured with (a crossing's steep section included), and its drive-dependent part is
divided by the gate probe's M2.
"""
import unittest

import numpy as np


def _cfg():
    from snail_solver import subharmonic_gate_scan as GS
    from snail_solver.device_utils import load_device
    from snail_solver.paths import resolve_device
    return GS.scan_config(load_device(resolve_device("6Gate4.7SNAIL.json")),
                          max_drag_channels=3, envelope_m=3)


class TestRidgeLaw(unittest.TestCase):

    def test_a_clean_ridge_is_reproduced_pointwise(self):
        from snail_solver.ridge_chirp import ridge_law, shift_MHz
        eta = np.linspace(0.2, 1.2, 21)
        R = 0.1 - 1.5 * eta ** 2
        law = ridge_law(eta, R, lam=1e-6)
        np.testing.assert_allclose(shift_MHz(law, eta), -1.5 * eta ** 2, atol=1e-3)
        self.assertAlmostEqual(law["delta0"], 0.1, places=3)

    def test_a_steep_section_is_followed_not_refused(self):
        """The +60 MHz shape: flat, a fast rise of ~2 MHz, flat again."""
        from snail_solver.ridge_chirp import ridge_law, shift_MHz
        eta = np.linspace(0.26, 1.3, 41)
        R = -0.3 * eta ** 2 + 2.0 / (1.0 + np.exp(-(eta - 1.07) / 0.01))
        law = ridge_law(eta, R)
        lo, hi = shift_MHz(law, [0.9, 1.25])
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 1.0)          # the step is in the chirp
        self.assertLessEqual(law["resid_MHz"], law["noise_MHz"])


class TestTheGateProbeIsMadePointwise(unittest.TestCase):
    """The ridge divided by M2: exact on |eta|^2, ~M4/M2 on |eta|^4."""

    def test_the_bias_is_the_moment_ratio(self):
        from snail_solver.ridge_chirp import ridge_law, shift_MHz
        from snail_solver.tune_up import probe_moments
        M2, M4 = probe_moments(_cfg())
        eta = np.linspace(0.26, 1.3, 41)
        for k2, k4 in ((-2.0, 0.0), (0.0, 1.0)):
            R = k2 * M2 * eta ** 2 + k4 * M4 * eta ** 4
            law = ridge_law(eta, R, lam=1e-6)
            got = shift_MHz(law, 1.2) / M2
            want = k2 * 1.2 ** 2 + k4 * (M4 / M2) * 1.2 ** 4
            self.assertAlmostEqual(got, want, delta=0.02)

    def test_law_from_table_divides_by_the_configured_m2(self):
        from snail_solver.ridge_chirp import law_from_table
        from snail_solver.tune_up import probe_moments
        cen = list(-0.1 * np.arange(12))
        law = law_from_table(TestLawFromTable()._table(cen), _cfg(), 0.85)
        self.assertAlmostEqual(law["M2"], float(probe_moments(_cfg())[0]), places=12)


class TestLawFromTable(unittest.TestCase):

    def _table(self, centres_MHz, span_MHz=10.0, n=15):
        off = np.linspace(-span_MHz / 2e3, span_MHz / 2e3, n)
        chev = []
        for i, c in enumerate(centres_MHz):
            met = 1.0 / (1.0 + ((off - c * 1e-3) / 1.5e-3) ** 2)
            chev.append({"eta": 0.3 + 0.05 * i, "offsets_GHz": off, "metric": met,
                         "span_MHz": span_MHz,
                         "fit": {"center_GHz": c * 1e-3, "hwhm_GHz": 1.5e-3,
                                 "depth": 1.0, "base": 0.0, "rmse": 1e-4,
                                 "vertex_GHz": c * 1e-3, "ok": True},
                         "quality": {"leak": 1e-4}})
        return {"chevrons": chev, "t_g_ref_ns": 107.0}

    def test_a_railed_row_is_reported(self):
        from snail_solver.ridge_chirp import law_from_table
        cen = list(-0.2 * np.arange(12) ** 1.2)
        cen[-1] = 4.9                           # on the +5 MHz edge
        law = law_from_table(self._table(cen), _cfg(), 0.85)
        self.assertTrue(law["railed"])

    def test_a_clean_table_gives_an_excursion(self):
        from snail_solver.ridge_chirp import law_from_table
        cen = list(-0.1 * np.arange(12))
        law = law_from_table(self._table(cen), _cfg(), 0.85)
        self.assertFalse(law["railed"])
        self.assertGreater(law["excursion_MHz"], 0.3)


if __name__ == "__main__":
    unittest.main()
