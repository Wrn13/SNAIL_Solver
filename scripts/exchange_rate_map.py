"""Drive-dependent a-b exchange rate J(w_p, |eta|) of the 2-qubit TQ device, and what a
calibrated sin^3 gate would need (user request 2026-12-03: the low-transfer dome at w_p ~0.75-1.15
GHz in results/leak_sweeps/kerrfree_eta_2026-11-05/figs/transfer.png).

The pulse area is set from J0 = 6 g3 lam_a lam_b (zhou_coupler.set_pump normalize_iswap), i.e.
J = J0 |eta| at all w_p and |eta|. Here J is measured instead: Floquet quasienergies of one
pump period, J = half the minimum |A>/|B> splitting over the pump offset (splitting^2 is a
parabola in the offset: min = 4 J^2, curvature 1 if the pair is clean). The offset of the
minimum is the drive-induced resonance shift. |eta| ramps 0.25 .. 2.0 and each step starts
its offset search at the previous minimum (resonance following).

Model: the transmon-quartic Hamiltonian, lab frame, exact powers (pad 3):
    H = sum w n + g3 PhiS^3 + g4 PhiS^4 + sum alpha/12 Phi_i^4,
    PhiS = s + lam (a + b) + h.c.,  Phi_i = a_i - lam s + h.c.,
    pump: PhiS += xi, Phi_i -= lam xi, xi = 2 |eta| cos(w_p t)   (the same displacement as the solver).
Linear frequencies are tuned so the dressed qubits sit at 3.5 and 3.5 + w_p (branch above).
Models: "tq" = the swept device (alpha -0.12); "tq_alpha0" = transmon quartic off (closest to
the original Zhou/Taylor model, which has no alpha cross terms).
Checked (scratch, 2026-12-03): weak-drive J/J0 matches the GPU solver to ~1%; N_c 10 vs 14 agree
at w_p 1.0; a 2-level model with J(eta) + resonance drift gives the solver's T at w_p 1.0.

    exchange_rate_map.py run OUT [--models tq,tq_alpha0] [--wp 0.3:2.0:0.05] [--workers 9 --threads 8]
    exchange_rate_map.py analyze OUT          -> OUT/calibration.json, OUT/figs/*.png, OUT/summary.md
    exchange_rate_map.py validate OUT --wp 0.9,1.0  (GPU/CPU solver on the predicted calibration)
"""
import argparse
import json
import os
import sys

TP = 3.141592653589793 * 2
G3, G4, LAM, WS, QA = 0.060, 0.00354, 0.1, 4.7, 3.5
ETAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
MODELS = {"tq": -0.12, "tq_alpha0": 0.0}
T_G0, ETA0 = None, 2.0          # nominal t_g0(|eta| 2) is filled in from the solver config


# ----------------------------------------------------------------------------- Floquet
def build(alpha, ns, nq=3, pad=3):
    import numpy as np
    lad = lambda n: np.diag(np.sqrt(np.arange(1, n)), 1)
    dims = [nq + pad, nq + pad, ns + pad]

    def emb(op, k):
        out = np.array([[1.0]])
        for j in range(3):
            out = np.kron(out, op if j == k else np.eye(dims[j]))
        return out
    x = [emb(lad(d) + lad(d).T, k) for k, d in enumerate(dims)]
    n = [emb(np.diag(np.arange(d, dtype=float)), k) for k, d in enumerate(dims)]
    keep = [i for i in range(int(np.prod(dims)))
            if all(o < m for o, m in zip(np.unravel_index(i, dims), (nq, nq, ns)))]
    sub = [tuple(int(v) for v in np.unravel_index(i, dims)) for i in keep]
    P = lambda A: A[np.ix_(keep, keep)]
    mp = np.linalg.matrix_power
    PS = x[2] + LAM * (x[0] + x[1])
    Pa, Pb = x[0] - LAM * x[2], x[1] - LAM * x[2]
    I = np.eye(len(PS))
    C = [G3 * mp(PS, 3) + G4 * mp(PS, 4) + alpha / 12 * (mp(Pa, 4) + mp(Pb, 4)),
         3 * G3 * mp(PS, 2) + 4 * G4 * mp(PS, 3) - LAM * alpha / 3 * (mp(Pa, 3) + mp(Pb, 3)),
         3 * G3 * PS + 6 * G4 * mp(PS, 2) + LAM ** 2 * alpha / 2 * (mp(Pa, 2) + mp(Pb, 2)),
         G3 * I + 4 * G4 * PS - LAM ** 3 * alpha / 3 * (Pa + Pb),
         (G4 + 2 * LAM ** 4 * alpha / 12) * I]
    return [P(c) for c in C], [P(k) for k in n], sub


class Device:
    def __init__(self, alpha, ns, wp):
        import numpy as np
        self.np = np
        self.C, self.N, self.sub = build(alpha, ns)
        ia, ib = QA, QA + wp
        for _ in range(10):                      # dressed qubits at QA, QA + wp
            fa, fb, _, _ = self.dressed(ia, ib)
            ia, ib = ia + QA - fa, ib + QA + wp - fb
        self.H0 = self.h0(ia, ib)
        _, _, self.A, self.B = self.dressed(ia, ib)

    def h0(self, ia, ib):
        return ia * self.N[0] + ib * self.N[1] + WS * self.N[2] + self.C[0]

    def dressed(self, ia, ib):
        np = self.np
        e, U = np.linalg.eigh(self.h0(ia, ib))
        pk = lambda o: int(np.argmax(np.abs(U[self.sub.index(o), :]) ** 2))
        g = e[pk((0, 0, 0))]
        return e[pk((1, 0, 0))] - g, e[pk((0, 1, 0))] - g, U[:, pk((1, 0, 0))], U[:, pk((0, 1, 0))]

    def split(self, wp, eta, dt=0.002):
        """|A>/|B> Floquet pair: |quasienergy difference| (GHz, folded) and their weights."""
        np = self.np
        c1, c2 = 0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6
        ww = ((0.25 + np.sqrt(3) / 6, 0.25 - np.sqrt(3) / 6), (0.25 - np.sqrt(3) / 6, 0.25 + np.sqrt(3) / 6))
        T = 1 / wp
        ns = int(np.ceil(T / dt))
        h = T / ns
        C = self.C

        def H(t):
            xi = 2 * eta * np.cos(TP * wp * t)
            return TP * (self.H0 + xi * C[1] + xi ** 2 * C[2] + xi ** 3 * C[3] + xi ** 4 * C[4])
        U = np.eye(len(self.H0), dtype=complex)
        for k in range(ns):
            H1, H2 = H((k + c1) * h), H((k + c2) * h)
            for w1, w2 in ww:                    # CF4 Magnus
                e, V = np.linalg.eigh(w1 * H1 + w2 * H2)
                U = (V * np.exp(-1j * e * h)) @ V.conj().T @ U
        ev, V = np.linalg.eig(U)
        eps = -np.angle(ev) / (TP * T)
        w = np.abs(V.conj().T @ self.A) ** 2 + np.abs(V.conj().T @ self.B) ** 2
        i, j = np.argsort(w)[-2:]
        return abs((eps[i] - eps[j] + wp / 2) % wp - wp / 2), float(w[i] + w[j])


def track(job):
    model, wp, ns, out = job
    import numpy as np
    dev = Device(MODELS[model], ns, wp)
    J0 = 6 * G3 * LAM ** 2
    prev, rows = 0.0, []
    for eta in ETAS:
        offs = prev + np.arange(-0.024, 0.02401, 0.004)
        s = [dev.split(wp + o, eta) for o in offs]
        k = int(np.argmin([v[0] for v in s]))
        fo = offs[k] + np.linspace(-0.004, 0.004, 5)
        f = [dev.split(wp + o, eta) for o in fo]
        a2, a1, a0 = np.polyfit(fo, np.array([v[0] for v in f]) ** 2, 2)
        o_min = -a1 / (2 * a2)
        J = float(np.sqrt(max(a0 - a1 ** 2 / (4 * a2), 0.0)) / 2)
        wmin = float(min(v[1] for v in f))
        ok = bool(0.8 < a2 < 1.25 and wmin > 1.6 and abs(o_min - offs[k]) < 0.006)
        r = {"model": model, "wp": wp, "eta": eta, "J_MHz": J * 1e3, "ratio": J / (J0 * eta),
             "offset_MHz": float(o_min * 1e3), "curv": float(a2), "pair_weight": wmin, "ok": ok, "N_c": ns}
        rows.append(r)
        if ok:
            prev = o_min
    with open(out, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return model, wp, sum(r["ok"] for r in rows)


# ----------------------------------------------------------------------------- analysis
def load(out):
    D = {}
    for line in open(os.path.join(out, "J.jsonl")):
        r = json.loads(line)
        D.setdefault((r["model"], r["wp"]), {})[r["eta"]] = r
    return D


def gate(np, rows, t_g, eta_pk, drift=True, offset=0.0, n=3001):
    """Two-level model: sin^3 envelope, J(eta) and resonance drift from the Floquet rows;
    returns transfer. offset (MHz) = fixed pump offset applied to the whole pulse."""
    E = np.array([0.0] + list(ETAS))
    J = np.array([0.0] + [rows[e]["J_MHz"] for e in ETAS]) * 1e-3
    O = np.array([0.0] + [rows[e]["offset_MHz"] for e in ETAS]) * 1e-3
    t = np.linspace(0, t_g, n)
    h = t[1] - t[0]
    eta = eta_pk * np.sin(np.pi * t / t_g) ** 3
    g = TP * np.interp(eta, E, J)
    d = TP * ((np.interp(eta, E, O) if drift else 0 * eta) - offset * 1e-3)
    psi = np.array([1, 0], complex)
    for k in range(n - 1):
        w = np.hypot(g[k], d[k] / 2)
        if w == 0:
            continue
        c, s = np.cos(w * h), np.sin(w * h) / w
        M = np.array([[c - 1j * s * d[k] / 2, -1j * s * g[k]], [-1j * s * g[k], c + 1j * s * d[k] / 2]])
        psi = M @ psi
    return float(abs(psi[1]) ** 2)


def analyze(out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = load(out)
    t_g0 = json.load(open(os.path.join(out, "config.json")))["t_g0_ns"]
    J0 = 6 * G3 * LAM ** 2 * 1e3
    cal = []
    for (model, wp), rows in sorted(D.items()):
        good = all(e in rows and rows[e]["ok"] for e in ETAS)
        c = {"model": model, "wp": wp, "complete": good}
        if good:
            c["T_nominal"] = gate(np, rows, t_g0, ETA0)
            c["T_nominal_no_drift"] = gate(np, rows, t_g0, ETA0, drift=False)
            # mean J over the sin^3 envelope vs peak |eta| -> shortest full swap with peak <= 2
            u = np.linspace(0, 1, 2001)
            E = np.array([0.0] + list(ETAS))
            Jv = np.array([0.0] + [rows[e]["J_MHz"] for e in ETAS])
            pks = np.linspace(0.1, 2.0, 96)
            mean = np.array([np.trapz(np.interp(p * np.sin(np.pi * u) ** 3, E, Jv), u) for p in pks])
            k = int(np.argmax(mean))
            tmin = 0.25 / (mean[k] * 1e-3)       # theta = 2 pi J t = pi/2  ->  t = 1/(4 J)
            c.update({"tg_min_ns": float(tmin), "eta_pk_at_tg_min": float(pks[k]),
                      "tg_min_over_tg0": float(tmin / t_g0)})
            # amplitude at the nominal length: smallest peak whose rotation reaches pi/2
            th = TP * mean * 1e-3 * t_g0
            hit = np.nonzero(th >= np.pi / 2)[0]
            c["eta_pk_at_tg0"] = float(pks[hit[0]]) if len(hit) else None
            c["drift_MHz_at_eta_pk"] = float(np.interp(pks[k], E, [0.0] + [rows[e]["offset_MHz"] for e in ETAS]))
        cal.append(c)
    json.dump(cal, open(os.path.join(out, "calibration.json"), "w"), indent=1)

    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    models = sorted({m for m, _ in D})
    fig, axes = plt.subplots(len(models), 2, figsize=(15, 4.6 * len(models)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for i, m in enumerate(models):
        wps = sorted(w for mm, w in D if mm == m)
        ax = axes[i, 0]
        for j, e in enumerate(ETAS):
            y = [D[(m, w)][e]["ratio"] if D[(m, w)].get(e, {}).get("ok") else np.nan for w in wps]
            ax.plot(wps, y, ".-", color=cmap(j / (len(ETAS) - 1)), label=f"|η| {e}")
        ax.axhline(1, color="k", lw=0.6)
        ax.axvline(WS - QA, color="#2a78d6", ls=":", lw=0.8)
        ax.text(WS - QA, 1.0, " q_b = w_s", color="#2a78d6", fontsize=8, transform=ax.get_xaxis_transform(), va="top")
        ax.set_ylim(0, 3)
        ax.set_ylabel("J / (J0 |η|)")
        ax.set_title(f"{m}: exchange rate vs the pulse's assumption J0|η| (J0 = {J0:.2f} MHz); "
                     "gaps = Floquet pair not clean (crossing)", fontsize=9)
        ax.legend(fontsize=7, ncol=4)
        ax.grid(alpha=0.3)
        ax = axes[i, 1]
        cc = [c for c in cal if c["model"] == m and c["complete"]]
        x = [c["wp"] for c in cc]
        ax.plot(x, [c["T_nominal"] for c in cc], "o-", ms=3, label="nominal gate T (2-level, J(η) + drift)")
        ax.plot(x, [c["T_nominal_no_drift"] for c in cc], "s--", ms=3, label="same, drift removed (ideal chirp)")
        ax2 = ax.twinx()
        ax2.plot(x, [c["tg_min_over_tg0"] for c in cc], "^-", color="#e0201b", ms=3,
                 label="shortest calibrated t_g / t_g0 (peak |η| <= 2)")
        ax2.set_ylabel("t_g,min / t_g0", color="#e0201b")
        ax2.set_ylim(0, max(4, np.nanmax([c["tg_min_over_tg0"] for c in cc] or [1]) * 1.05))
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("transfer")
        ax.set_xlabel("w_p = q_b - q_a (GHz)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
        ax.grid(alpha=0.3)
        axes[i, 0].set_xlabel("w_p = q_b - q_a (GHz)")
    fig.suptitle("2-qubit TQ device (g3 60, g4 3.54 MHz, λ 0.1, w_s 4.7), Floquet exchange rate and calibration", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figs", "exchange_rate.png"), dpi=140)
    plt.close(fig)

    S = ["# Exchange-rate map: calibration summary\n",
         f"t_g0 = {t_g0:.1f} ns (nominal, peak |eta| 2). t_g,min = shortest sin^3 full swap with peak |eta| <= 2 "
         "(2-level estimate from J(eta); the drift column is the resonance shift a chirp must follow).\n",
         "| model | w_p | T nominal | T no drift | peak eta for t_g0 | t_g,min (ns) | at peak eta | t_g,min/t_g0 | drift (MHz) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in cal:
        if not c["complete"]:
            S.append(f"| {c['model']} | {c['wp']:.2f} | incomplete (crossing) | | | | | | |")
            continue
        e0 = "-" if c["eta_pk_at_tg0"] is None else f"{c['eta_pk_at_tg0']:.2f}"
        S.append(f"| {c['model']} | {c['wp']:.2f} | {c['T_nominal']:.2f} | {c['T_nominal_no_drift']:.2f} | {e0} | "
                 f"{c['tg_min_ns']:.0f} | {c['eta_pk_at_tg_min']:.2f} | {c['tg_min_over_tg0']:.2f} | {c['drift_MHz_at_eta_pk']:+.1f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(S) + "\n")
    print("\n".join(S))


# ----------------------------------------------------------------------------- solver check
def validate(out, wps, model):
    """Run the production solver (leak_sweep_gpu.run_batch, 16 coupler levels) on the predicted
    shortest calibration: t_g = t_g,min, peak |eta| = eta_pk_at_tg_min, fixed offset = drift."""
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jax
    jax.config.update("jax_enable_x64", True)
    import leak_sweep as L
    import leak_sweep_gpu as G
    from snail_solver.device_utils import build_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.transmon_quartic_coupler import TransmonQuarticCoupler
    cfgj = json.load(open(os.path.join(out, "config.json")))
    L.DEVICE = cfgj["devices"][model]
    dev, branch = L.device()
    cal = {(c["model"], c["wp"]): c for c in json.load(open(os.path.join(out, "calibration.json")))}
    t_g0 = cfgj["t_g0_ns"]

    def prep(wp, t_g, amp, off):
        cfg = config_at_wp(dev, wp, branch=branch, levels=16)
        cpl, _, pk = build_coupler(cfg, t_g, amp, off)
        cpl = TransmonQuarticCoupler.from_zhou(cpl)
        lin = np.real(np.diag(sum(cpl.omega[m] * (cpl.ad_ops[m] @ cpl.a_ops[m]) for m in range(cpl.n_modes))))
        return dict(cpl=cpl, t_g=t_g, pk=float(pk), lin=lin, D=L.dressed_comp(cpl, cpl.static_hamiltonian()), wp=wp)
    preps, meta = [], []
    for wp in wps:
        c = cal.get((model, round(wp, 3)))
        if not c or not c["complete"]:
            print(f"{model} w_p {wp}: no complete calibration")
            continue
        t_g, pk = c["tg_min_ns"], c["eta_pk_at_tg_min"]
        amp = pk / (ETA0 * t_g0 / t_g)            # normalize_iswap gives peak 2 t_g0 / t_g
        for off in (0.0, c["drift_MHz_at_eta_pk"] * 1e-3):
            preps.append(prep(wp, t_g, amp, off))
            meta.append({"model": model, "wp": wp, "t_g_ns": t_g, "eta_pk": pk, "amp_scale": amp, "offset_MHz": off * 1e3})
    rows = G.run_batch(preps, ETA0, 16, 0.3)
    with open(os.path.join(out, "validate.jsonl"), "a") as fh:
        for m, r in zip(meta, rows):
            m.update({"transfer": r["transfer"], "leak": r["leak"], "eta_peak_solver": r["eta_peak"]})
            fh.write(json.dumps(m) + "\n")
            print(json.dumps(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyze", "validate"])
    ap.add_argument("out")
    ap.add_argument("--models", default="tq,tq_alpha0")
    ap.add_argument("--wp", default="0.3:2.0:0.05")
    ap.add_argument("--nc", type=int, default=12)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.mode == "analyze":
        return analyze(a.out)
    if a.mode == "validate":
        return validate(a.out, [float(v) for v in a.wp.split(",")], a.models.split(",")[0])
    os.environ.update({k: str(a.threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    import multiprocessing as mp
    import numpy as np
    if ":" in a.wp:
        lo, hi, st = map(float, a.wp.split(":"))
        wps = [round(v, 3) for v in np.arange(lo, hi + st / 2, st)]
    else:
        wps = [float(v) for v in a.wp.split(",")]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "J.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["model"], r["wp"]))
    jobs = [(m, w, a.nc, path) for m in a.models.split(",") for w in wps if (m, w) not in done]
    jobs.sort(key=lambda j: -1 / j[1])           # slow (low w_p) first
    print(f"{len(jobs)} (model, w_p) jobs, {a.workers} workers x {a.threads} threads", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for m, w, nok in pool.imap_unordered(track, jobs):
            print(f"{m} w_p {w:.3f}: {nok}/{len(ETAS)} clean", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
