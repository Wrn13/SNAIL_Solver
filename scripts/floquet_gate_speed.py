"""What slows the iSWAP at w_p = 0.9-1.1 GHz? Floquet doublet tracking (2026-11-17).

The pass-A chevrons of calib_kf_eta2_0.900_1.100GHz_2026-11-16 show the swap rate falling to
~0.37 of its small-|eta| value at |eta| = 2 with no leakage, while at w_p = 1.8-2.0 GHz the same
device keeps ~0.8. Here, for a constant pump of amplitude |eta| (snail_solver.floquet, lab
frame, no RWA, the gate scan's 16-level device at that w_p), the |100>/|010> iSWAP doublet is
followed from |eta| = 0 to 2:

    g_eff(|eta|) = (S / 2) sin 2theta,  S = doublet quasienergy splitting,
    sin 2theta = 2 sqrt(w100 w010) / (w100 + w010)  (mixing of each doublet mode)

which removes the doublet's own Stark detuning. r = g_eff / (slope at small |eta| x |eta|) is
the rate relative to linear growth. Per |eta| it also records the doublet modes' Fock
composition (which states they hybridise with) and the diabatic energies (floquet.track's
windowed-mean definition) of the states near the doublet, giving the dressed beats

    A conversion   E001 - E100 - w_p        B-coupler   E001 - E010 (k = 0; same number)
    |101>,|011>    E101 - E100 - w_s-ish    (second excitation on the coupler)

Variants (same w_p) isolate the cause: g4 = 0; coupler pushed +0.5 GHz; coupler cut to 2 or 4
levels; qubits cut to 2 levels.

    floquet_gate_speed.py [--wps 0.9,0.95,1.0,1.05,1.1,1.5,1.9] [--variants full,...]
writes OUT/<variant>_wp<w_p>.json, OUT/summary.md, OUT/figs/*.png
"""
import argparse
import copy
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
DEVICE = "devices/6Gate4.7SNAIL_kerrfree.json"
OUT = "results/floquet/gate_speed_0p9_1p1_2026-11-17"
TWO_PI = 2 * np.pi
VARIANTS = ["full", "g4off", "ws+0.5", "cpl2", "cpl3", "cpl4", "cpl6", "qb2"]
DIAB = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1), (0, 1, 1), (2, 0, 0),
        (0, 2, 0), (1, 1, 0)]


def build(w_p, variant):
    from snail_solver.device_utils import build_coupler, load_device
    from snail_solver.floquet import model_from_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    dev = copy.deepcopy(load_device(DEVICE))
    levels = 16
    if variant == "g4off":
        dev["g4_GHz"] = 0.0
    elif variant == "ws+0.5":
        dev["coupler_freq_GHz"] = float(dev["coupler_freq_GHz"]) + 0.5
    elif variant.startswith("cpl"):
        levels = int(variant[3:])
    elif variant == "qb2":
        dev["qubit_levels"] = 2
    cfg = config_at_wp(dev, w_p, branch="above", levels=levels)
    cpl, wp, _ = build_coupler(cfg, 100.0, 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    return model_from_coupler(cpl, wp), [o / TWO_PI for o in cpl.omega]


def occ_of(model, i):
    occ, r = [], i
    for d in reversed(model.dims):
        occ.append(r % d)
        r //= d
    return tuple(reversed(occ))


def wrap(x, w):
    return x - w * np.round(x / w)


def run(job):
    w_p, variant, etas = job
    from snail_solver.floquet import period_propagator, quasienergies
    m, omegas = build(w_p, variant)
    dim = m.H0.shape[0]
    occs = [occ_of(m, i) for i in range(dim)]
    i100, i010 = m.fock_index([1, 0, 0]), m.fock_index([0, 1, 0])
    i000 = m.fock_index([0, 0, 0])
    cpl_mask = np.array([o[2] >= 1 for o in occs])
    bare = np.real(np.diag(m.H0))
    diab = {o: m.fock_index(list(o)) for o in DIAB if all(o[k] < m.dims[k] for k in range(3))}
    dprev = {o: bare[i] for o, i in diab.items()}
    win = 0.15 * TWO_PI
    rows = []
    for eta in etas:
        eps, V = quasienergies(m, period_propagator(m, eta, 1000))
        P = np.abs(V) ** 2
        wc = P[i100] + P[i010]
        a, b = np.argsort(wc)[::-1][:2]
        S = abs(wrap(eps[a] - eps[b], m.w_p)) / TWO_PI
        s2 = [2 * np.sqrt(P[i100, j] * P[i010, j]) / max(wc[j], 1e-30) for j in (a, b)]
        g = 0.5 * S * float(np.mean(s2))
        comp = []
        for j in (a, b):
            top = np.argsort(P[:, j])[::-1][:6]
            comp.append({"".join(map(str, occs[k])): float(P[k, j]) for k in top})
        g0 = int(np.argmax(P[i000]))
        top0 = np.argsort(P[:, g0])[::-1][:5]
        ground = {"coupler_weight": float(P[cpl_mask, g0].sum()),
                  "composition": {"".join(map(str, occs[k])): float(P[k, g0]) for k in top0}}
        E = {}
        for o, i in diab.items():
            Ei = dprev[o]
            for _ in range(3):
                e = Ei + wrap(eps - Ei, m.w_p)
                mk = np.abs(e - Ei) < win
                if not mk.any():
                    break
                Ei = float(P[i, mk] @ e[mk] / P[i, mk].sum())
            dprev[o] = Ei
            E["".join(map(str, o))] = Ei / TWO_PI
        rows.append({"eta": float(eta), "split_GHz": float(S), "sin2theta": [float(x) for x in s2],
                     "g_eff_MHz": 1e3 * g, "doublet_weight": [float(wc[a]), float(wc[b])],
                     "coupler_weight": [float(P[cpl_mask, a].sum()), float(P[cpl_mask, b].sum())],
                     "composition": comp, "ground": ground, "diabatic_GHz": E})
    wpg = m.w_p / TWO_PI
    sl = rows[1]["g_eff_MHz"] / rows[1]["eta"] if len(rows) > 1 and rows[1]["eta"] > 0 else np.nan
    for r in rows:
        d = r["diabatic_GHz"]
        r["r_rate"] = r["g_eff_MHz"] / (sl * r["eta"]) if r["eta"] > 0 else 1.0
        r["beat_conv_A_MHz"] = 1e3 * (d["001"] - d["100"] - wpg) if "001" in d else None
        r["beat_B_cpl_MHz"] = 1e3 * (d["001"] - d["010"]) if "001" in d else None
    out = {"w_p_GHz": w_p, "variant": variant, "omegas_GHz": omegas, "dims": list(m.dims),
           "g_slope_MHz_per_eta": sl, "rows": rows}
    json.dump(out, open(os.path.join(OUT, f"{variant}_wp{w_p:.3f}.json"), "w"), indent=1)
    r2 = rows[-1]
    print(f"{variant:7s} w_p {w_p:.3f}: slope {sl:.3f} MHz/|eta|, r(2) = {r2['r_rate']:.3f}, "
          f"cpl weight {max(r2['coupler_weight']):.3f} (ground {r2['ground']['coupler_weight']:.3f})",
          flush=True)
    return out


def summarize(res):
    lines = ["| variant | w_p (GHz) | g slope (MHz/\\|η\\|) | r(1.0) | r(2.0) | coupler weight at 2.0, doublet / ground | "
             "A-conversion beat 0 → 2 (MHz) | top non-computational component at 2.0 |",
             "|---|---|---|---|---|---|---|---|"]
    for o in sorted(res, key=lambda o: (VARIANTS.index(o["variant"]), o["w_p_GHz"])):
        R = {round(r["eta"], 3): r for r in o["rows"]}
        r1, r2 = R.get(1.0), o["rows"][-1]
        comp = {}
        for c in r2["composition"]:
            for k, v in c.items():
                if k not in ("100", "010"):
                    comp[k] = max(comp.get(k, 0), v)
        top = ", ".join(f"|{k}⟩ {v:.3f}" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])[:3])
        b0, b2 = o["rows"][0]["beat_conv_A_MHz"], r2["beat_conv_A_MHz"]
        bs = f"{b0:+.0f} → {b2:+.0f}" if b0 is not None else "—"
        lines.append(f"| {o['variant']} | {o['w_p_GHz']:.3f} | {o['g_slope_MHz_per_eta']:.3f} | "
                     f"{r1['r_rate'] if r1 else float('nan'):.3f} | {r2['r_rate']:.3f} | "
                     f"{max(r2['coupler_weight']):.3f} / {r2['ground']['coupler_weight']:.3f} | {bs} | {top} |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for o in sorted(res, key=lambda o: o["w_p_GHz"]):
        if o["variant"] != "full":
            continue
        e = [r["eta"] for r in o["rows"]]
        ax[0].plot(e, [r["r_rate"] for r in o["rows"]], label=f"ω_p = {o['w_p_GHz']:.2f}")
        ax[1].plot(e, [max(r["coupler_weight"]) for r in o["rows"]], label=f"ω_p = {o['w_p_GHz']:.2f}")
    ax[0].set_ylabel("g_eff / (small-|η| slope × |η|)")
    ax[1].set_ylabel("coupler weight of the doublet modes")
    for a in ax:
        a.set_xlabel("|η|")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle("iSWAP doublet under a constant pump (Floquet), full 16-level model")
    fig.savefig(os.path.join(OUT, "figs", "rate_vs_eta_full.png"), dpi=130, bbox_inches="tight")
    wps = sorted({o["w_p_GHz"] for o in res if o["variant"] != "full"})
    if wps:
        fig, axs = plt.subplots(1, len(wps), figsize=(6 * len(wps), 5), squeeze=False)
        for a, w in zip(axs[0], wps):
            for o in res:
                if abs(o["w_p_GHz"] - w) < 1e-9:
                    e = [r["eta"] for r in o["rows"]]
                    a.plot(e, [r["r_rate"] for r in o["rows"]], label=o["variant"])
            a.set_title(f"ω_p = {w:.2f} GHz")
            a.set_xlabel("|η|")
            a.set_ylabel("rate / linear")
            a.legend(fontsize=8)
            a.grid(alpha=0.3)
        fig.savefig(os.path.join(OUT, "figs", "rate_vs_eta_variants.png"), dpi=130,
                    bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wps", default="0.9,0.95,1.0,1.05,1.1,1.5,1.9")
    ap.add_argument("--variant-wps", default="1.0,1.1", help="w_p values for the non-full variants")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--eta-step", type=float, default=0.05)
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    etas = np.round(np.arange(0, 2.0 + 1e-9, a.eta_step), 4)
    jobs = [(float(w), "full", etas) for w in a.wps.split(",")]
    for v in a.variants.split(","):
        if v != "full":
            jobs += [(float(w), v, etas) for w in a.variant_wps.split(",")]
    with Pool(min(a.procs, len(jobs))) as p:
        res = p.map(run, jobs, chunksize=1)
    summarize(res)
    plot(res)


if __name__ == "__main__":
    main()
