"""floquet_drag: the Floquet-beat channels reduce to the plain ones and carry exact jets."""
import json
import os

import numpy as np
import pytest

from snail_solver import floquet_drag as FD
from snail_solver.device_utils import build_coupler
from snail_solver.envelope import DragChannel

CFG = dict(qubit_freqs_GHz=[3.5, 5.2], coupler_freq_GHz=4.7, qubit_levels=3, coupler_levels=6,
           g3_GHz=0.06, lam_a=0.1, lam_b=0.1, anharm_qubit_GHz=-0.12,
           envelope="sine_power", envelope_m=3)
T_G = 138.8889


def _cpl():
    cpl, _w, _pk = build_coupler(CFG, T_G, 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    return cpl


def test_empty_poly_matches_plain_channel():
    ts = np.linspace(0, T_G, 101)
    plain = DragChannel(0.12, n_pump=3, n_photon=3, quotient_rule=True)
    flq = FD.FloquetDragChannel(0.12, n_pump=3, n_photon=3, quotient_rule=True)
    a, b = _cpl(), _cpl()
    FD.attach(a, [plain])
    FD.attach(b, [flq])
    ea = a._eta_at(a._pump_tones[0], ts)
    eb = b._eta_at(b._pump_tones[0], ts)
    assert np.array_equal(ea, eb)


def test_stark_beat_follows_envelope_and_jets_are_exact():
    cpl = _cpl()
    ch = FD.FloquetDragChannel(0.15, n_pump=2, n_photon=2, quotient_rule=True,
                               stark_poly_GHz=(0.0, -0.08, 0.01))
    tone = FD.attach(cpl, [ch])
    ts = np.linspace(5.0, T_G - 5.0, 41)
    eta = tone.envelope.value_at(ts)
    want = 2 * np.pi * (0.15 - 0.08 * eta ** 2 + 0.01 * eta ** 3)
    assert np.allclose(tone.channel_detuning(ch, ts), want, rtol=0, atol=1e-12)
    jet = tone.channel_detuning_jet(ch, ts, 2)
    jets = tone.channel_detuning_jets([ch], ts, 2)[0]
    assert all(np.allclose(x, y) for x, y in zip(jet, jets))
    h = 1e-3
    d1 = (tone.channel_detuning(ch, ts + h) - tone.channel_detuning(ch, ts - h)) / (2 * h)
    d2 = (tone.channel_detuning(ch, ts + h) - 2 * tone.channel_detuning(ch, ts)
          + tone.channel_detuning(ch, ts - h)) / h ** 2
    assert np.allclose(jet[1], d1, atol=1e-8)
    assert np.allclose(jet[2], d2, atol=1e-5)


def test_negative_k_conjugates():
    rec = dict(w_p_GHz=0.8, input="110", partner="001", k=-2, share=0.9, kind="none",
               eta_star=None, min_abs_MHz=50.0, captured_min=0.9,
               eta_grid=list(np.linspace(0, 1, 21)),
               beat_MHz=list(100.0 - 50.0 * np.linspace(0, 1, 21) ** 2))
    ch = FD.to_channel(rec)
    assert (ch.n_pump, ch.n_photon) == (2, 2)
    assert ch.beat_GHz == pytest.approx(-0.1)
    assert ch.stark_poly_GHz[1] == pytest.approx(0.05, abs=1e-9)


def test_crossing_refused():
    rec = dict(w_p_GHz=0.8, input="110", partner="001", k=2, share=0.9, kind="cross",
               eta_star=0.5, min_abs_MHz=0.1, captured_min=0.9, eta_grid=[0, 1], beat_MHz=[1, -1])
    ok, why = FD.eligible(rec)
    assert not ok and "chirp" in why
