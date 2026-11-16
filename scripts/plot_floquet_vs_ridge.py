"""Floquet-predicted iSWAP resonance shift vs the measured ridge (Kerr-free |eta| = 2.0 calibration).

For each chosen calibrated column (w_p):
  * measured ridge: the stored chevron centres delta_MHz(eta_pk) (col_*_rabi.npz), each from a
    gate-shaped probe (sin^3) of peak |eta_pk| -- a pulse-averaged shift;
  * Floquet static shift delta_F(eta): at static |eta|, the |100>/|010> doublet splitting S of
    the Floquet quasienergies at pump offsets d = -10, 0, +10 MHz is fitted to
    S^2 = (d - D)^2 + G^2; D(eta) is where the doublet is resonant (same Hamiltonian as the scan,
    floquet.model_from_coupler, 16 coupler levels);
  * Floquet prediction of the measured points: delta_F averaged over the probe shape,
    <delta> = int s(t) delta_F(eta_pk s(t)) dt / int s(t) dt ("rabi" moment weighting);
  * the calibration's applied pump offset: wp_offset + chirp(t) (Legendre in u = 2t/t_g - 1),
    plotted against the calibrated pulse's |eta(t)| on its rising half.

Writes R/figs/floquet_vs_ridge.png and R/figs/floquet_vs_ridge.json.

Usage:  plot_floquet_vs_ridge.py [--wp 1.500,1.516,...] [--workers 8]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

R = "results/calibrated/drag_curve_kerrfree_eta2_16lvl_2026-11-06"
DEVICE = "devices/6Gate4.7SNAIL_kerrfree.json"
ETAS = np.round(np.arange(0.0, 2.001, 0.1), 3)


def find_column(wp):
    import glob
    best = None
    for f in glob.glob(f"{R}/*/passA_fine/columns/col_*_eta2.json"):
        if "lo_passC" in f:
            continue
        d = json.load(open(f))
        if abs(d["w_p_GHz"] - wp) < 5e-4 and os.path.exists(f.replace(".json", "_rabi.npz")):
            best = f
    return best


def floquet_shift(wp):
    """v3 ridge (scripts/floquet_ridge.py): off-resonant +/-40 MHz, the states' weight
    centroids followed by extrapolation (+/-20 MHz window); D(eta) in MHz, absolute."""
    from floquet_ridge import ridge
    from snail_solver.device_utils import build_coupler, load_device
    from snail_solver.subharmonic_convergence import config_at_wp
    dev = {**load_device(DEVICE), "envelope": "sine_power", "envelope_m": 3}
    cfg = config_at_wp(dev, wp, branch="above", levels=16)
    cpl, _, _ = build_coupler(cfg, 69.444, 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    e, D, info = ridge(cpl, wp, etas=ETAS)
    return wp, list(D), list(np.minimum(info["captured_plus"], info["captured_minus"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp", default="1.500,1.516,1.646,1.654,1.804,1.834,1.885,1.985")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--validate", default="", help="extra w_p list scored (rms) but not drawn")
    a = ap.parse_args()
    wps = [float(x) for x in a.wp.split(",")]
    extra = [float(x) for x in a.validate.split(",") if x]
    with ProcessPoolExecutor(a.workers) as ex:
        fl = {wp: (D, G) for wp, D, G in ex.map(floquet_shift, wps + extra)}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from numpy.polynomial import legendre as Lg
    from snail_solver.envelope import SinePowerRamp

    n = len(wps)
    cols = 4
    fig, axes = plt.subplots(-(-n // cols), cols, figsize=(16, 4.2 * -(-n // cols)), squeeze=False)
    out = {}
    for ax, wp in zip(axes.ravel(), wps):
        f = find_column(wp)
        d = json.load(open(f))
        z = np.load(f.replace(".json", "_rabi.npz"), allow_pickle=True)
        e_m, r_m = z["eta"], z["delta_MHz"]
        D, G = fl[wp]
        # Floquet static shift, interpolated
        eg = np.linspace(0, 2.0, 401)
        Df = np.interp(eg, ETAS, D)
        # probe-averaged prediction at each measured peak eta
        s = SinePowerRamp(1.0, 1.0, m=3).value_at(np.linspace(0, 1, 801), np)
        pred = [float(np.sum(s * np.interp(ep * s, ETAS, D)) / np.sum(s)) for ep in e_m]
        # calibration's applied offset vs |eta(t)| on the rising half
        op = d["operating_point"]
        t_g = op["t_g_ns"]
        tt = np.linspace(0, t_g / 2, 300)
        sh = SinePowerRamp(1.0, t_g, m=3).value_at(tt, np)
        eta_t = sh * (2.0 * op["amp_scale"] * 69.444 / t_g)     # area-normalized: peak ~ 2 amp_scale t_g0/t_g
        coeffs = d["chirp"]["coeffs_GHz"] or [0.0]
        chirp = Lg.legval(2 * tt / t_g - 1, coeffs) * 1e3 + op["wp_offset_GHz"] * 1e3
        ax.plot(e_m, r_m, "o", ms=3, color="#111111", label="measured ridge (gate probe)")
        ax.plot(e_m, pred, "-", color="#c0392b", lw=1.6, label="Floquet, probe-averaged")
        ax.plot(eg, Df, "--", color="#c0392b", lw=1.0, label="Floquet, static |η|")
        ax.plot(eta_t, chirp, "-", color="#2a78d6", lw=1.3, label="applied: offset + chirp(t)")
        ax.set_title(f"ω_p = {wp:.3f} GHz", fontsize=10)
        ax.set_xlabel("|η|")
        ax.set_ylabel("resonance offset (MHz)")
        ax.grid(True, color="0.9", lw=0.6)
        ok = np.isfinite(r_m)
        rms = float(np.sqrt(np.nanmean((np.array(pred)[ok] - r_m[ok]) ** 2))) if ok.any() else np.nan
        ax.text(0.03, 0.04, f"rms(Floquet − measured) {rms:.2f} MHz",
                transform=ax.transAxes, fontsize=7.5, color="0.3")
        out[f"{wp:.3f}"] = {"eta_floquet": ETAS.tolist(), "D_MHz": D, "captured": G, "eta_meas": e_m.tolist(),
                            "ridge_MHz": [None if not np.isfinite(x) else float(x) for x in r_m],
                            "floquet_probe_avg_MHz": pred, "rms_MHz": rms}
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7.5, loc="upper left", frameon=False)
    # validation over every scored column: rms(probe-averaged Floquet - measured)
    from snail_solver.envelope import SinePowerRamp as _S
    s_ = _S(1.0, 1.0, m=3).value_at(np.linspace(0, 1, 801), np)
    val = {}
    for wp in wps + extra:
        f = find_column(wp)
        z = np.load(f.replace(".json", "_rabi.npz"), allow_pickle=True)
        e_m, r_m = z["eta"], z["delta_MHz"]
        pr = np.array([np.sum(s_ * np.interp(ep * s_, ETAS, fl[wp][0])) / np.sum(s_) for ep in e_m])
        ok = np.isfinite(r_m)
        val[f"{wp:.3f}"] = {"rms_MHz": float(np.sqrt(np.mean((pr[ok] - r_m[ok]) ** 2))) if ok.any() else None,
                            "span_measured_MHz": float(np.ptp(r_m[ok])) if ok.any() else None,
                            "n_finite": int(ok.sum()),
                            "min_captured": float(np.min(fl[wp][1]))}
    json.dump(val, open(f"{R}/figs/floquet_vs_ridge_validation.json", "w"), indent=1)
    fig.suptitle("iSWAP resonance offset vs |η|: Floquet (v3) prediction vs the measured ridge "
                 "(Kerr-free g4 = 3.54 MHz, |η| = 2.0 calibration, 16 coupler levels)", fontsize=11)
    fig.tight_layout()
    os.makedirs(f"{R}/figs", exist_ok=True)
    fig.savefig(f"{R}/figs/floquet_vs_ridge.png", dpi=140)
    json.dump(out, open(f"{R}/figs/floquet_vs_ridge.json", "w"), indent=1)
    print(f"-> {R}/figs/floquet_vs_ridge.png")
    for k, v in sorted(val.items()):
        print(k, v)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    main()
