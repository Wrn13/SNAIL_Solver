r"""Is the low-g4 "overheated" region of the g4 x w_p maps a chaotic region?

The coupler alone, exactly the SNAIL part of the transmon-quartic model the g4 scans use
(snail_solver/transmon_quartic_coupler.py), lab frame, no RWA:

    H(t) = w_s s^dag s + g3 Phi^3 + g4 Phi^4 ,   Phi = (s + s^dag) + 2 |eta(t)| cos(w_p t)

(the charge pump displaces the coupler, so it enters only through the nonlinearity). The
qubits (lambda = 0.1) are left out: the question is about the coupler's own dynamics.

Two tests, each a definition of chaos taken from the literature:

1. CLASSICAL -- positive maximal Lyapunov exponent (Benettin, Galgani, Giorgilli & Strelcyn,
   Meccanica 15, 9 (1980)). s -> alpha = x + i p, H_cl = w |alpha|^2 + g3 Phi^3 + g4 Phi^4,
   Phi = 2x + d(t):
        dx/dt = w p ,  dp/dt = -w x - (3 g3 Phi^2 + 4 g4 Phi^3)
   plus the tangent (variational) equations, renormalised every 1 ns. Initial conditions
   are drawn from the coupler vacuum's Wigner function (x, p ~ N(0, 1/4)), so the result
   says whether the state the gate starts in lies in a chaotic sea. Done at constant peak
   |eta| (the Floquet Hamiltonian of the pulse peak). Also: truncated-Wigner (TWA) run of
   the real sin^3 pulse, which gives the classical maximum photon number to compare with
   the scan's overheating.

2. QUANTUM -- Floquet quasienergy level-spacing ratio (Oganesyan & Huse, PRB 75, 155111
   (2007); reference values Atas, Bogomolny, Giraud & Roux, PRL 110, 084101 (2013)):
        r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1}),  s_n = consecutive quasienergy spacings
   <r> = 2 ln 2 - 1 = 0.386 for an integrable (Poisson) spectrum, 0.531 for a chaotic one with
   time-reversal symmetry (COE: H(t) is real in the Fock basis and even in t). The one-period
   propagator is built in N Fock levels (powers formed with padding, as the scan model does).
   High Fock states are truncation artefacts, so only Floquet modes with <n> < n_keep enter,
   and N is varied to check the answer does not depend on the cutoff.

Usage:
    python scripts/coupler_chaos_test.py classical --out DIR
    python scripts/coupler_chaos_test.py floquet   --out DIR
    python scripts/coupler_chaos_test.py compare   --out DIR     (needs the g4 scans)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

TWO_PI = 2.0 * np.pi
W_S = TWO_PI * 4.7          # coupler, rad/ns
G3 = TWO_PI * 0.060
ETAS = {1.3: 106.8376, 2.0: 69.4444, 2.8: 49.6032, 3.2: 43.4028}   # |eta| -> t_g (ns) of each scan
SCANS = {1.3: "results/g4_scan/kf_g4_scan_tq_eta1p3_2026-11-16",
         2.0: "results/g4_scan/kf_g4_scan_tq_eta2_2026-11-12",
         2.8: "results/g4_scan/kf_g4_scan_tq_eta2p8_2026-11-19"}
R_POISSON, R_COE = 2 * np.log(2) - 1, 0.5307


# ----------------------------------------------------------------------------- envelope
def envelope(t, t_g, xp=np):
    """SinePowerRamp(1, t_g, m=3), no plateau, in closed form:
    R(u) = 3/4 [(1 - cos u) - (1 - cos^3 u)/3], u = pi t / t_r, t_r = t_g / 2, mirrored."""
    t_r = t_g / 2.0
    tt = xp.where(t <= t_r, t, t_g - t)
    tt = xp.clip(tt, 0.0, t_r)
    c = xp.cos(np.pi * tt / t_r)
    return 0.75 * ((1.0 - c) - (1.0 - c ** 3) / 3.0)


def check_envelope():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from snail_solver.envelope import SinePowerRamp
    t_g = 69.4444
    ref = SinePowerRamp(1.0, t_g, m=3)
    t = np.linspace(0, t_g, 501)
    err = np.max(np.abs(envelope(t, t_g) - np.array([ref.value(x) for x in t])))
    assert err < 1e-12, err
    return err


# ----------------------------------------------------------------------------- classical
def classical(args):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")     # the GPU belongs to the running scan
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    wps = np.round(np.arange(args.wp_lo, args.wp_hi + 1e-9, args.wp_step), 4)
    g4s = np.round(np.arange(0.0, args.g4_hi + 1e-9, args.g4_step), 4)
    etas = [float(e) for e in args.etas.split(",")]
    E, Wp, G = np.meshgrid(etas, wps, g4s, indexing="ij")
    E, Wp, G = E.ravel(), Wp.ravel(), G.ravel()
    P, M = E.size, args.traj
    rng = np.random.default_rng(args.seed)
    x0 = rng.normal(0, 0.5, (P, M))          # vacuum Wigner: <x^2> = <p^2> = 1/4
    p0 = rng.normal(0, 0.5, (P, M))
    v = rng.normal(size=(2, P, M))
    v /= np.sqrt((v ** 2).sum(0))

    wp = jnp.asarray(TWO_PI * Wp)[:, None]
    g4 = jnp.asarray(TWO_PI * G / 1000.0)[:, None]
    eta = jnp.asarray(E)[:, None]
    tg = jnp.asarray([ETAS[e] for e in E])[:, None]
    dt, K = args.dt, int(round(1.0 / args.dt))       # renormalise every 1 ns
    PHI_ESC = args.phi_esc

    def rhs(t, y, pulse):
        x, p, dx, dp, alive = y
        amp = eta * (envelope(t, tg, jnp) if pulse else 1.0)
        phi = 2.0 * x + 2.0 * amp * jnp.cos(wp * t)
        F = 3 * G3 * phi ** 2 + 4 * g4 * phi ** 3
        Fp = 6 * G3 * phi + 12 * g4 * phi ** 2
        a = alive
        return (a * W_S * p, a * (-W_S * x - F), a * W_S * dp, a * (-W_S * dx - 2 * Fp * dx))

    def rk4(t, s, pulse):
        x, p, dx, dp, alive = s
        def add(k, h):
            return (x + h * k[0], p + h * k[1], dx + h * k[2], dp + h * k[3], alive)
        k1 = rhs(t, s, pulse)
        k2 = rhs(t + dt / 2, add(k1, dt / 2), pulse)
        k3 = rhs(t + dt / 2, add(k2, dt / 2), pulse)
        k4 = rhs(t + dt, add(k3, dt), pulse)
        new = [s[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(4)]
        phi_abs = jnp.abs(2 * new[0])
        alive = alive * (phi_abs < PHI_ESC) * jnp.all(jnp.isfinite(jnp.stack(new)), axis=0)
        return (*new, alive)

    def make_block(pulse):
        @jax.jit
        def block(carry, t0):
            s, logsum, nmax = carry
            def body(i, c):
                s, nmax = c
                s = rk4(t0 + i * dt, s, pulse)
                n = s[0] ** 2 + s[1] ** 2 - 0.5
                return (s, jnp.maximum(nmax, jnp.where(s[4] > 0, n, nmax)))
            s, nmax = jax.lax.fori_loop(0, K, body, (s, nmax))
            x, p, dx, dp, alive = s
            norm = jnp.sqrt(dx ** 2 + dp ** 2)
            logsum = logsum + jnp.where(alive > 0, jnp.log(norm), 0.0)
            s = (x, p, dx / norm, dp / norm, alive)
            return (s, logsum, nmax), None
        return block

    out = {}
    z = jnp.zeros((P, M))
    for mode in ("constant", "pulse"):
        pulse = mode == "pulse"
        T = args.T if not pulse else float(max(ETAS.values())) + 1.0
        nblk = int(np.ceil(T / 1.0))
        s = (jnp.asarray(x0), jnp.asarray(p0), jnp.asarray(v[0]), jnp.asarray(v[1]),
             jnp.ones((P, M)))
        carry = (s, z, z.copy())
        block = make_block(pulse)
        t_start, half = time.time(), None
        for b in range(nblk):
            carry, _ = block(carry, b * 1.0)
            if b + 1 == nblk // 2:
                half = np.asarray(carry[1]) / (nblk // 2)
            if b % 25 == 0:
                print(f"[{mode}] {b}/{nblk} ns  {time.time() - t_start:.0f}s", flush=True)
        s, logsum, nmax = carry
        out[mode] = dict(lam=np.asarray(logsum) / nblk, lam_half=half,
                         alive=np.asarray(s[4]), nmax=np.asarray(nmax))
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "classical.npz"), eta=E, w_p=Wp, g4=G,
                        **{f"{m}_{k}": v for m, d in out.items() for k, v in d.items()},
                        x0=x0, p0=p0, dt=dt, T=args.T, phi_esc=PHI_ESC)
    print("wrote", os.path.join(args.out, "classical.npz"))


# ----------------------------------------------------------------------------- floquet
def _coupler_ops(N, pad=4):
    D = N + pad
    a = np.diag(np.sqrt(np.arange(1, D)), 1)
    X = a + a.T
    pw = {k: np.linalg.matrix_power(X, k)[:N, :N] for k in (1, 2, 3, 4)}
    return np.diag(np.arange(N, dtype=float)), pw


def floquet_point(job):
    """Quasienergy spacing ratios of one (eta, w_p, g4, N)."""
    from scipy.linalg import expm
    eta, wp_GHz, g4_MHz, N, n_keep, dt = job
    n, X = _coupler_ops(N)
    g4 = TWO_PI * g4_MHz / 1000.0
    H0 = W_S * n + G3 * X[3] + g4 * X[4]
    H1 = 3 * G3 * X[2] + 4 * g4 * X[3]           # x d
    H2 = 3 * G3 * X[1] + 6 * g4 * X[2]           # x d^2
    H3 = 4 * g4 * X[1]                           # x d^3   (d^3, d^4 * 1 dropped: global phase)
    wp = TWO_PI * wp_GHz
    T = TWO_PI / wp
    steps = int(np.ceil(T / dt))
    h = T / steps
    U = np.eye(N, dtype=complex)
    for k in range(steps):
        d = 2 * eta * np.cos(wp * (k + 0.5) * h)
        U = expm(-1j * h * (H0 + d * H1 + d * d * H2 + d ** 3 * H3)) @ U
    lam, V = np.linalg.eig(U)
    theta = np.mod(np.angle(lam), TWO_PI)
    nbar = (np.abs(V) ** 2 * np.arange(N)[:, None]).sum(0)
    unit = np.abs(np.abs(lam) - 1).max()
    res = {"eta": eta, "w_p": wp_GHz, "g4": g4_MHz, "N": N, "unitarity": float(unit)}
    for tag, sel in (("all", np.ones(N, bool)), ("low", nbar < n_keep)):
        th = np.sort(theta[sel])
        if th.size < 4:
            res[f"r_{tag}"] = []
            continue
        s = np.diff(np.concatenate([th, [th[0] + TWO_PI]]))
        s2 = np.roll(s, -1)
        res[f"r_{tag}"] = (np.minimum(s, s2) / np.maximum(s, s2)).tolist()
    # Fock-space spreading of the Floquet mode with most vacuum weight
    k0 = np.argmax(np.abs(V[0]) ** 2)
    res["vac_mode_nbar"] = float(nbar[k0])
    res["vac_mode_ipr"] = float((np.abs(V[:, k0]) ** 4).sum())
    return res


def floquet(args):
    from multiprocessing import Pool
    etas = [float(e) for e in args.etas.split(",")]
    centers = [float(c) for c in args.centers.split(",")]
    g4s = np.round(np.arange(0.0, args.g4_hi + 1e-9, args.g4_step), 4)
    Ns = [int(x) for x in args.levels.split(",")]
    jobs = [(e, round(c + 0.002 * j, 4), float(g), N, args.n_keep, args.dt)
            for e in etas for c in centers for j in range(-args.window, args.window + 1)
            for g in g4s for N in Ns]
    print(len(jobs), "Floquet jobs", flush=True)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "floquet.jsonl")
    t0 = time.time()
    with Pool(args.procs) as pool, open(path, "w") as f:
        for i, r in enumerate(pool.imap_unordered(floquet_point, jobs, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("wrote", path)


# ----------------------------------------------------------------------------- compare
def cross_g(g4s, y):
    """First g4 at which y (a fraction vs g4) drops below 0.5."""
    idx = np.where(np.asarray(y) < 0.5)[0]
    return g4s[idx[0]] if idx.size else np.nan


def scan_top(eta, w_p, g4):
    """top_max of the scan point (w_p, g4), or nan; reads only that g4 folder."""
    import glob
    if eta not in SCANS:
        return np.full(len(w_p), np.nan)
    d = os.path.join(SCANS[eta], f"g4_{g4:.2f}".replace(".", "p"))
    rows = {}
    for f in glob.glob(os.path.join(d, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "top_max" in r:
                rows[round(r["w_p_GHz"], 3)] = r["top_max"]
    return np.array([rows.get(round(w, 3), np.nan) for w in w_p])


def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = args.out
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    report = []
    c = np.load(os.path.join(out, "classical.npz"))
    E, Wp, G = c["eta"], c["w_p"], c["g4"]
    lam, alive = c["constant_lam"], c["constant_alive"]
    chaotic = (lam > args.lam_c) | (alive < 1)          # escaped counts as unbounded heating
    f_chaos = chaotic.mean(1)
    f_esc = (alive < 1).mean(1)
    nmax_pulse = np.median(np.where(c["pulse_alive"] > 0, c["pulse_nmax"], 1e3), axis=1)

    # histogram of lambda: is there a gap between regular and chaotic orbits?
    fig, ax = plt.subplots(figsize=(6, 3.5))
    l = lam[alive > 0]
    ax.hist(np.log10(np.clip(l, 1e-4, None)), bins=120, color="0.3")
    ax.axvline(np.log10(args.lam_c), color="C3", ls="--", label=f"threshold {args.lam_c} /ns")
    ax.set_xlabel("log10 finite-time Lyapunov exponent (1/ns), T = %g ns" % c["T"])
    ax.set_ylabel("trajectories"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(figs, "lyapunov_hist.png"), dpi=150)
    plt.close(fig)

    etas = sorted(set(E.tolist()))
    wps, g4s = np.unique(Wp), np.unique(G)
    hot_all = np.full(E.size, np.nan)
    for e in etas:
        for g in g4s:
            m = (E == e) & (G == g)
            hot_all[m] = scan_top(e, Wp[m], g)
    hot = hot_all > 1e-3

    fig, axes = plt.subplots(len(etas), 3, figsize=(15, 3.6 * len(etas)), squeeze=False)
    report.append("# Classical test (Lyapunov) vs the scan's overheating\n")
    report.append(f"chaotic trajectory: finite-time Lyapunov exponent > {args.lam_c} /ns over "
                  f"{c['T']:g} ns at constant peak |eta|, or escape (|Phi| > {c['phi_esc']:g}).\n")
    report.append("| eta | points | agreement (f_chaos>0.5 vs hot) | <f_chaos> on hot | "
                  "<f_chaos> on cold | g4 at 50% hot (scan) | g4 at <f_chaos>=0.5 |")
    report.append("|---|---|---|---|---|---|---|")
    for i, e in enumerate(etas):
        m = (E == e) & np.isfinite(hot_all)
        A = f_chaos[E == e].reshape(len(wps), len(g4s)).T
        H = hot_all[E == e].reshape(len(wps), len(g4s)).T
        ext = [wps[0], wps[-1], g4s[0], g4s[-1]]
        for ax, Z, title, kw in (
                (axes[i, 0], A, f"classical chaotic fraction, |eta| = {e}", dict(vmin=0, vmax=1, cmap="magma")),
                (axes[i, 1], (H > 1e-3).astype(float), f"scan overheated (top > 1e-3), |eta| = {e}", dict(vmin=0, vmax=1, cmap="Reds")),
                (axes[i, 2], np.log10(np.clip(nmax_pulse[E == e].reshape(len(wps), len(g4s)).T, 0.1, 1e3)),
                 f"TWA pulse: median max n (log10), |eta| = {e}", dict(vmin=-1, vmax=3, cmap="viridis"))):
            im = ax.imshow(Z, origin="lower", aspect="auto", extent=ext, **kw)
            ax.set_title(title, fontsize=9); ax.set_xlabel("w_p (GHz)"); ax.set_ylabel("g4 (MHz)")
            fig.colorbar(im, ax=ax)
        if not m.any():
            report.append(f"| {e} | 0 (no finished scan) | - | - | - | - | "
                          f"{cross_g(g4s, [f_chaos[(E == e) & (G == g)].mean() for g in g4s]):.2f} |")
            continue
        agree = np.mean((f_chaos[m] > 0.5) == hot[m])
        fh = f_chaos[m & hot].mean() if (m & hot).any() else np.nan
        fc = f_chaos[m & ~hot].mean() if (m & ~hot).any() else np.nan
        hot_by_g = np.array([np.nanmean(hot[(E == e) & (G == g)]) for g in g4s])
        ch_by_g = np.array([f_chaos[(E == e) & (G == g)].mean() for g in g4s])

        report.append(f"| {e} | {m.sum()} | {agree:.2f} | {fh:.2f} | {fc:.2f} | "
                      f"{cross_g(g4s, hot_by_g):.2f} | {cross_g(g4s, ch_by_g):.2f} |")
    fig.tight_layout(); fig.savefig(os.path.join(figs, "classical_vs_scan.png"), dpi=130)
    plt.close(fig)
    report.append(f"\nescaped fraction (|Phi| > {c['phi_esc']:g}) at g4 = 0: " + ", ".join(
        f"eta {e}: {f_esc[(E == e) & (G == 0)].mean():.2f}" for e in etas))
    report.append("\nfraction of chaotic trajectories vs g4 (mean over w_p):\n")
    report.append("| g4 | " + " | ".join(f"eta {e} chaos / hot" for e in etas) + " |")
    report.append("|---|" + "---|" * len(etas))
    for g in g4s:
        cells = []
        for e in etas:
            mm = (E == e) & (G == g)
            cells.append(f"{f_chaos[mm].mean():.2f} / {np.nanmean(hot[mm]):.2f}")
        report.append(f"| {g:.2f} | " + " | ".join(cells) + " |")

    # ---- Floquet
    path = os.path.join(out, "floquet.jsonl")
    if os.path.exists(path):
        rows = [json.loads(x) for x in open(path)]
        report.append("\n# Quantum test (Floquet spacing ratio)\n")
        report.append(f"<r> over the w_p window (Poisson {R_POISSON:.3f}, COE {R_COE:.3f}); "
                      "'low' = only Floquet modes with <n> below n_keep.\n")
        keys = sorted({(r["eta"], r["N"]) for r in rows})
        centers = sorted({round(r["w_p"], 1) for r in rows})
        gl = sorted({r["g4"] for r in rows})
        fig, axes = plt.subplots(1, len(centers), figsize=(4.2 * len(centers), 3.6), squeeze=False)
        for j, cen in enumerate(centers):
            ax = axes[0, j]
            for (e, N) in keys:
                y, yerr = [], []
                for g in gl:
                    rr = sum((r["r_low"] for r in rows if r["eta"] == e and r["N"] == N
                              and r["g4"] == g and abs(r["w_p"] - cen) < 0.05), [])
                    y.append(np.mean(rr) if rr else np.nan)
                    yerr.append(np.std(rr) / np.sqrt(max(len(rr), 1)) if rr else np.nan)
                ax.errorbar(gl, y, yerr=yerr, marker="o", ms=3, capsize=2,
                            ls="-" if N == max(k[1] for k in keys) else ":",
                            label=f"|eta| {e}, N {N}")
            ax.axhline(R_POISSON, color="0.5", ls="--"); ax.axhline(R_COE, color="k", ls="--")
            ax.set_title(f"w_p ~ {cen:.1f} GHz", fontsize=9)
            ax.set_xlabel("g4 (MHz)"); ax.set_ylabel("<r> (low-n Floquet modes)")
            ax.set_ylim(0.3, 0.62)
        axes[0, -1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(figs, "floquet_r.png"), dpi=140)
        plt.close(fig)
        report.append("| eta | N | g4 | " + " | ".join(f"<r> w_p~{c:.1f}" for c in centers)
                      + " | scan hot fraction (same w_p) |")
        report.append("|---|---|---|" + "---|" * (len(centers) + 1))
        for (e, N) in keys:
            for g in gl:
                cells, hf = [], []
                for cen in centers:
                    sel = [r for r in rows if r["eta"] == e and r["N"] == N and r["g4"] == g
                           and abs(r["w_p"] - cen) < 0.05]
                    rr = sum((r["r_low"] for r in sel), [])
                    cells.append(f"{np.mean(rr):.3f}±{np.std(rr) / np.sqrt(len(rr)):.3f}"
                                 if rr else "-")
                    if abs(g / 0.05 - round(g / 0.05)) < 1e-6 and e in SCANS:
                        hf.extend(scan_top(e, [r["w_p"] for r in sel], g) > 1e-3)
                tail = f" | {np.mean(hf):.2f} |" if hf else " | - |"
                report.append(f"| {e} | {N} | {g:.2f} | " + " | ".join(cells) + tail)
        report.append(f"\nmax |1 - |lambda|| (unitarity of the Floquet operator): "
                      f"{max(r['unitarity'] for r in rows):.1e}")
    open(os.path.join(out, "results.md"), "w").write("\n".join(report) + "\n")
    print("\n".join(report))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["classical", "floquet", "compare", "check"])
    ap.add_argument("--out", default="results/studies/coupler_chaos_2026-11-24")
    ap.add_argument("--etas", default="1.3,2.0,2.8,3.2")
    ap.add_argument("--wp-lo", type=float, default=0.05)
    ap.add_argument("--wp-hi", type=float, default=2.0)
    ap.add_argument("--wp-step", type=float, default=0.05)
    ap.add_argument("--g4-hi", type=float, default=3.0)
    ap.add_argument("--g4-step", type=float, default=0.1)
    ap.add_argument("--traj", type=int, default=32)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--phi-esc", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--centers", default="0.3,0.7,1.1,1.4")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--levels", default="60")
    ap.add_argument("--n-keep", type=float, default=20.0)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--lam-c", type=float, default=0.03)
    args = ap.parse_args()
    if args.what == "classical":
        classical(args)
    elif args.what == "floquet":
        floquet(args)
    elif args.what == "compare":
        compare(args)
    else:
        print("envelope max error vs SinePowerRamp:", check_envelope())


if __name__ == "__main__":
    main()
