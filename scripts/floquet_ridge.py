"""Floquet prediction of the iSWAP resonance offset vs static |eta| (the "ridge"), v2.

v1 (plot_floquet_vs_ridge.py) fitted the splitting of the two Floquet modes with the most
|100>/|010> weight at pump offsets -10/0/+10 MHz; it broke wherever a spectator crossed the
doublet (wrong pair picked). v2:

* evaluates the spectrum OFF the swap resonance, at pump offsets d = +/- D0 (default 40 MHz,
  >> the ~7 MHz swap coupling), where |100> and |010> barely mix and can be followed apart;
* v3 (default, follow="weight"): follows each state's WEIGHT -- the centroid of its bare-state
  weight within +/- W of the energy extrapolated from the last two |eta| steps -- so at an
  avoided crossing it stays diabatic. v2 (follow="overlap") instead followed the Floquet
  mode by eigenvector overlap and switched onto spectators at avoided crossings.
* v2: follows each state's Floquet mode by eigenvector overlap with the previous |eta| (each
  qubit's own Stark shift is large, -30 MHz at |eta| = 1 to -140 MHz at 1.5 for |100>, but
  mostly common-mode), and gives it a DIABATIC energy: the state's weight-averaged
  quasienergy over the modes within +/- W (default 20 MHz) of the followed mode, so a
  spectator crossing that a pulse passes quickly is averaged over, not jumped onto;
* follows both states from |eta| = 0 in steps of 0.1;
* returns D(eta) = 1/2 sum_{+-} [E_010 - E_100 - w_p](d = +-D0) - beat(eta = 0): the pump
  offset at which the doublet is resonant (the leading swap repulsion g^2/(beat - d) is
  odd in d and cancels in the average), relative to the nominal pump frequency (as the
  measured ridge); D(0) is the static dressing offset.

Also returns the diabatic quality: the captured weight of each state in its window (1 =
clean; a dip marks a spectator crossing inside the window).

    from floquet_ridge import ridge
    eta, D_MHz, info = ridge(cpl, w_p_GHz)          # cpl: a built ZhouCoupler at w_p
"""
import numpy as np

TWO_PI = 2.0 * np.pi


def _fold(e, ref, w_p):
    """e shifted by a multiple of w_p to lie within w_p/2 of ref."""
    return ref + (e - ref + 0.5 * w_p) % w_p - 0.5 * w_p


def _diabatic(eps, V, idx, prev_vec, prev_E, w_p, win):
    """Diabatic energy of state `idx`: follow its Floquet mode by overlap with the previous
    one (any Stark shift size), then average the state's weight over the modes within `win`
    of that mode (a small-gap spectator crossing is averaged, not jumped onto)."""
    ov = np.abs(prev_vec.conj() @ V) ** 2
    j = int(np.argmax(ov))
    e = _fold(eps, _fold(eps[j], prev_E, w_p), w_p)   # fold everything next to the followed mode
    w = np.abs(V[idx, :]) ** 2
    m = np.abs(e - e[j]) < win
    E = float(w[m] @ e[m] / w[m].sum()) if w[m].sum() > 1e-9 else float(e[j])
    return E, float(w[m].sum()), V[:, j], float(ov[j])


def _centroid(eps, V, idx, E_pred, w_p, win, iters=5):
    """v3: the state's weight centroid within `win` of a predicted energy, re-centred.
    Follows the WEIGHT of the bare-character state, so at an avoided crossing it stays on
    the diabatic state (where the weight is) instead of the adiabatic branch."""
    w = np.abs(V[idx, :]) ** 2
    e = _fold(eps, E_pred, w_p)
    E = E_pred
    cap = 0.0
    for _ in range(iters):
        m = np.abs(e - E) < win
        cap = float(w[m].sum())
        if cap < 1e-9:
            return E_pred, 0.0
        E = float(w[m] @ e[m] / cap)
    return E, cap


def ridge(cpl, w_p_GHz, etas=None, offset_MHz=40.0, window_MHz=20.0, n_steps=1000,
          follow="weight"):
    from snail_solver.floquet import model_from_coupler, period_propagator, quasienergies
    etas = np.round(np.arange(0.0, 2.001, 0.1), 3) if etas is None else np.asarray(etas)
    i1, i2 = cpl.fock_index([1, 0, 0]), cpl.fock_index([0, 1, 0])
    win = window_MHz * 1e-3 * TWO_PI
    beats, caps = {}, {}
    for sgn in (+1, -1):
        d = sgn * offset_MHz * 1e-3
        m = model_from_coupler(cpl, w_p_GHz + d)
        prev, hists = {}, {}
        b, c = [], []
        for k, eta in enumerate(etas):
            eps, V = quasienergies(m, period_propagator(m, float(eta), n_steps))
            if k == 0:                              # eta = 0: the dressed static states
                for i in (i1, i2):
                    j = int(np.argmax(np.abs(V[i, :]) ** 2))
                    prev[i] = (V[:, j], float(eps[j]))
            out = {}
            for i in (i1, i2):
                if follow == "overlap":                  # v2
                    E, cap, vec, _ = _diabatic(eps, V, i, prev[i][0], prev[i][1], m.w_p, win)
                    prev[i] = (vec, E)
                else:                                    # v3: weight centroid, extrapolated
                    hist = hists.setdefault(i, [])
                    E_pred = prev[i][1] if len(hist) < 2 else 2 * hist[-1] - hist[-2]
                    E, cap = _centroid(eps, V, i, E_pred, m.w_p, win)
                    hist.append(E)
                    prev[i] = (prev[i][0], E)
                out[i] = (E, cap)
            beat = out[i2][0] - out[i1][0] - m.w_p
            beat = (beat + 0.5 * m.w_p) % m.w_p - 0.5 * m.w_p
            b.append(beat)
            c.append(min(out[i1][1], out[i2][1]))
        beats[sgn], caps[sgn] = np.array(b), np.array(c)
    # resonance offset: pump frequency w_p + D with E_010 - E_100 = w_p + D; the beat above
    # is measured at w_p + d, so D = beat + d; average the two sides
    D = 0.5 * ((beats[+1] + offset_MHz * 1e-3 * TWO_PI) + (beats[-1] - offset_MHz * 1e-3 * TWO_PI))
    D_MHz = D / TWO_PI * 1e3          # absolute: relative to the nominal pump w_p (as the ridge)
    return etas, D_MHz, {"captured_plus": caps[+1], "captured_minus": caps[-1],
                         "beat_plus_MHz": beats[+1] / TWO_PI * 1e3,
                         "beat_minus_MHz": beats[-1] / TWO_PI * 1e3}
