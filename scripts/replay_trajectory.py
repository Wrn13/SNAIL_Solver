"""Time-resolved replay of one calibrated column: where does the population go, and when?

Rebuilds the column's calibrated pulse exactly as subharmonic_gate_scan scores it
(sine_power envelope with the column's envelope_m, config_at_wp + device_utils.build_coupler with the column's operating point and chirp; no
DRAG, i.e. the pass A pulse), evolves each computational input |A B c> = |00 0>, |01 0>,
|10 0>, |11 0> on the exact Hamiltonian (ZhouCoupler.evolve_trajectory) and records every
basis-state population vs time. Checks the final leakage against the column's stored value
(the replay is only trusted if they agree).

Writes OUT/<tag>.npz (t_ns, eta_t, pops[input, time, state], labels) and OUT/<tag>.png:
top, |eta(t)| with the crossing drive eta* marked; then one panel per input with the
states that ever exceed --min-pop.

    replay_trajectory.py COLUMN_JSON [--device D] [--levels 16] [--branch above]
                         [--points 600] [--min-pop 0.01] [--eta-star 1.874] [--out DIR]
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from snail_solver.device_utils import build_coupler, load_device  # noqa: E402
from snail_solver.subharmonic_convergence import config_at_wp  # noqa: E402

INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
COLORS = ("#2a78d6", "#c0392b", "#e08a00", "#2ca02c", "#8e44ad", "#555555", "#17becf",
          "#8c564b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("column")
    ap.add_argument("--device", default="devices/6Gate4.7SNAIL_kerrfree.json")
    ap.add_argument("--levels", type=int, default=16)
    ap.add_argument("--branch", default="above")
    ap.add_argument("--points", type=int, default=600)
    ap.add_argument("--min-pop", type=float, default=0.01)
    ap.add_argument("--eta-star", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = json.load(open(a.column))
    op = d["operating_point"]
    chirp = [float(c) for c in d["chirp"]["coeffs_GHz"]]
    # the scan plays a sine_power envelope with the column's envelope_m (pass A: m = 3),
    # not the device file's raised cosine (subharmonic_gate_scan.with_envelope)
    dev = {**load_device(a.device), "envelope": "sine_power",
           "envelope_m": int(d.get("envelope_m") or 3)}
    cfg = config_at_wp(dev, d["w_p_GHz"], branch=a.branch,
                       levels=int(d.get("coupler_levels") or a.levels),
                       chirp_coeffs_GHz=chirp)
    t_g = float(op["t_g_ns"])
    cpl, w_p, peak = build_coupler(cfg, t_g, op["amp_scale"], op["wp_offset_GHz"],
                                   op.get("spec_abs_GHz"), op.get("drag_beat_GHz"),
                                   chirp_coeffs_GHz=chirp,
                                   drag_n_pump=int(op.get("drag_n_pump") or 1))
    t = np.linspace(0.0, t_g, a.points)
    eta_t = np.abs(np.asarray(cpl._eta_at(cpl._pump_tones[0], t), dtype=complex))
    labels = [cpl.decode_index(i) for i in range(cpl.dim)]
    sub = [cpl.fock_index([i, j, 0]) for i, j in INPUTS]
    pops = np.zeros((len(INPUTS), t.size, cpl.dim))
    t0 = time.time()
    for k, (i, j) in enumerate(INPUTS):
        psi = cpl.evolve_trajectory([i, j, 0], t)
        pops[k] = np.abs(psi) ** 2
    leak = 1.0 - pops[:, -1, :][:, sub].sum(axis=1)
    print(f"w_p {d['w_p_GHz']:.3f} GHz, t_g {t_g:.2f} ns, peak |eta| {peak:.3f}, "
          f"{time.time() - t0:.0f} s")
    print(f"final leakage per input {np.round(leak, 4)}  mean {leak.mean():.4f}  "
          f"(stored {d['fidelity']['leakage']:.4f})")

    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(a.column)))), "trajectories")
    os.makedirs(out, exist_ok=True)
    tag = os.path.basename(a.column).replace(".json", "")
    lab = ["".join(str(x) for x in l) for l in labels]
    np.savez(os.path.join(out, tag + ".npz"), t_ns=t, eta_t=eta_t, pops=pops,
             labels=np.array(lab), leak=leak)

    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.8, 1, 1, 1, 1], hspace=0.12))
    axes[0].plot(t, eta_t, color="#333333", lw=1.4)
    axes[0].set_ylabel("|η(t)|")
    if a.eta_star:
        axes[0].axhline(a.eta_star, color="#8e44ad", lw=0.8, ls="--")
        axes[0].text(t[2], a.eta_star, f" η* = {a.eta_star:g} (Floquet crossing)",
                     va="bottom", fontsize=8, color="#8e44ad")
        cross = t[np.where(np.diff(np.sign(eta_t - a.eta_star)) != 0)[0]]
        for ax in axes:
            for c in cross:
                ax.axvline(c, color="#8e44ad", lw=0.7, ls="--", alpha=0.6)
    for k, (i, j) in enumerate(INPUTS):
        ax = axes[k + 1]
        big = np.where(pops[k].max(axis=0) >= a.min_pop)[0]
        big = big[np.argsort(-pops[k][:, big].max(axis=0))][:len(COLORS)]
        for c, s in zip(COLORS, big):
            ax.plot(t, pops[k][:, s], color=c, lw=1.3, label=f"|{lab[s]}⟩")
        ax.set_ylabel(f"input |{i}{j}0⟩")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, color="#e5e5e5", lw=0.6)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False,
                  title=f"leak {leak[k]:.3f}", title_fontsize=8)
    axes[-1].set_xlabel("time (ns)")
    fig.suptitle(f"Population vs time, calibrated pass A pulse at ω_p = {d['w_p_GHz']:.3f} GHz "
                 f"(|η| = {peak:.2f}, t_g = {t_g:.1f} ns; states |A B c⟩, c = coupler)",
                 fontsize=10)
    fig.subplots_adjust(top=0.95, right=0.84, left=0.09, bottom=0.05)
    fig.savefig(os.path.join(out, tag + ".png"), dpi=130)
    print("->", os.path.join(out, tag + ".png"))


if __name__ == "__main__":
    main()
