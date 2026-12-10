"""Floquet branch map of the 1 MHz-wide scan's device at a larger TRANSMON truncation, GPU.

Same physics, discretisation and storage as `floquet_branch_map.py` (exponential
midpoint, `--steps` per period, Hungarian branch tracking by `snail_solver.floquet.track`),
with `qubit_levels` raised (default 10) so qubit |3>..|9> states can show up as leak
partners. At 10 x 10 x 12 = 1200 states the CPU propagator costs ~50 core-min per |eta|,
so the one-period propagators are built on the GPU:

  * H(t) is real symmetric and c(t) = 2|eta| cos(w_p t) is even about T/2, so the
    midpoint product over the second half-period is the TRANSPOSE of the first:
    U(T) = U(T/2)^T U(T/2) -- exact for the midpoint rule, half the work.
  * each step exp(-i H dt) is applied to U by its Taylor series in real arithmetic
    (H real, U = Ur + i Ui), the diagonal shifted to centre the spectrum (the phase
    exp(-i s T) is put back); the degree is chosen so the 1-norm remainder is < 1e-16.

Subcommands (run from the repo root):

  check  DELTA_MHZ          GPU vs `floquet.period_propagator` at 3 transmon levels
                            (must agree to ~1e-12), then the step convergence at
                            `--qubit-levels`, |eta| = eta_max (midpoint N vs 2N)
  props  OUTDIR             GPU: U(T) for every (delta, |eta|) of this --shard i/n,
                            -> OUTDIR/q<Q>_levels<L>/U/d<delta>.npy (complex128)
  track  OUTDIR             CPU pool: as U files appear, track and write
                            OUTDIR/q<Q>_levels<L>/levels<L>/d<delta>.npz in
                            `floquet_branch_map.py`'s format (+ "columns": the full
                            population vector of the |000>/|100>/|010>/|110> branches),
                            deleting each U file once its npz is written

`analyze_floquet_map.py OUTDIR/q<Q>_levels<L> [SCAN] <L>` then reads it unchanged.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import floquet_branch_map as M  # noqa: E402

# the original watch list first (analysis scripts index by key), then qubit |3>/|2>
# partners the 3-level maps could not hold
WATCH = M.WATCH + ((3, 0, 0), (0, 3, 0), (2, 1, 0), (1, 2, 0), (3, 0, 1), (0, 3, 1),
                   (2, 0, 2), (0, 2, 2))
COLUMNS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))
TAYLOR_TOL = 1e-16


def model(delta, qubit_levels, levels):
    from snail_solver import floquet as F
    dev, branch = M.device()
    dev = dict(dev)
    dev["qubit_levels"] = int(qubit_levels)
    return F.model_at_detuning(dev, delta * 1e-3, branch=branch, levels=levels)


def pieces(m):
    """Real A_k with H = sum_k c^k A_k (as `floquet.period_propagator` builds them)."""
    from math import comb
    dim = m.H0.shape[0]
    nmax = max(m.g_n)
    X = np.real(m.Xs)
    assert np.abs(np.imag(m.Xs)).max() == 0 and np.abs(np.imag(m.H0)).max() == 0
    P = [np.eye(dim)]
    for _ in range(nmax):
        P.append(P[-1] @ X)
    A = [np.zeros((dim, dim)) for _ in range(nmax + 1)]
    for n, g in m.g_n.items():
        for k in range(n + 1):
            A[k] = A[k] + g * comb(n, k) * P[n - k]
    A[0] = A[0] + np.real(m.H0)
    return A


def taylor_degree(x):
    K, term = 0, 1.0
    while True:
        K += 1
        term *= x / K
        if term * x / (K + 1) < TAYLOR_TOL:
            return K


def gpu_propagators(m, etas, n_steps, batch=48, device=None):
    """(len(etas), dim, dim) complex128 one-period propagators, midpoint rule."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    if n_steps % 2:
        raise ValueError("n_steps must be even (half-period symmetry)")
    A = pieces(m)
    dim = A[0].shape[0]
    d0 = np.diag(A[0])
    s = 0.5 * (d0.max() + d0.min())
    A[0] = A[0] - s * np.eye(dim)
    dt = m.period / n_steps
    cmax = 2.0 * float(np.max(etas))
    bound = dt * sum(cmax ** k * np.abs(a).sum(axis=0).max() for k, a in enumerate(A))
    K = taylor_degree(bound)
    dev = device or jax.devices()[0]
    Aj = jax.device_put(jnp.stack([jnp.asarray(a) for a in A]), dev)
    phase = np.cos(m.w_p * (np.arange(n_steps // 2) + 0.5) * dt)
    phj = jax.device_put(jnp.asarray(phase), dev)

    @jax.jit
    def half(eta_b):
        b = eta_b.shape[0]
        Ur = jnp.broadcast_to(jnp.eye(dim), (b, dim, dim))
        Ui = jnp.zeros((b, dim, dim))

        def step(j, UU):
            Ur, Ui = UU
            c = 2.0 * eta_b * phj[j]
            H = Aj[0][None] + sum((c ** k)[:, None, None] * Aj[k][None]
                                  for k in range(1, Aj.shape[0]))

            def term(k, st):
                Xr, Xi, Sr, Si = st
                f = dt / k                      # (-i dt / k) H (Xr + i Xi)
                Yr = f * (H @ Xi)
                Yi = -f * (H @ Xr)
                return Yr, Yi, Sr + Yr, Si + Yi
            _, _, Sr, Si = jax.lax.fori_loop(1, K + 1, term, (Ur, Ui, Ur, Ui))
            return Sr, Si
        Ur, Ui = jax.lax.fori_loop(0, n_steps // 2, step, (Ur, Ui))
        # U(T) = U1^T U1 (transpose, not adjoint)
        Tr, Ti = jnp.swapaxes(Ur, 1, 2), jnp.swapaxes(Ui, 1, 2)
        return Tr @ Ur - Ti @ Ui, Tr @ Ui + Ti @ Ur

    out = np.empty((len(etas), dim, dim), dtype=complex)
    for i in range(0, len(etas), batch):
        eb = jax.device_put(jnp.asarray(np.asarray(etas[i:i + batch], float)), dev)
        r, im = half(eb)
        out[i:i + batch] = np.asarray(r) + 1j * np.asarray(im)
    return out * np.exp(-1j * s * m.period), K


def sub(outdir, q, L):
    return os.path.join(outdir, f"q{q}_levels{L}")


def cmd_check(a):
    from snail_solver import floquet as F
    d = float(a.target)
    m3 = model(d, 3, a.levels)
    etas = [0.0, 0.7, a.eta_max]
    t = time.time()
    Ug, K = gpu_propagators(m3, etas, a.steps)
    print(f"[q3 L{a.levels}] GPU {time.time() - t:.1f}s (Taylor degree {K})", flush=True)
    for e, U in zip(etas, Ug):
        Uc = F.period_propagator(m3, e, a.steps)
        print(f"  eta {e:.2f}: max|U_gpu - U_cpu| = {np.abs(U - Uc).max():.2e}", flush=True)
    m = model(d, a.qubit_levels, a.levels)
    for e in (0.7, a.eta_max):
        t = time.time()
        (U1,), K = gpu_propagators(m, [e], a.steps)
        t1 = time.time() - t
        (U2,), _ = gpu_propagators(m, [e], 2 * a.steps)
        e1 = np.sort(F.quasienergies(m, U1)[0])
        e2 = F.quasienergies(m, U2)[0]
        # nearest-match quasienergy differences (mod w_p), MHz
        dd = (e2[None, :] - e1[:, None] + 0.5 * m.w_p) % m.w_p - 0.5 * m.w_p
        dmin = np.abs(dd).min(axis=1) / (2 * np.pi) * 1e3
        print(f"[q{a.qubit_levels} L{a.levels}] eta {e:.2f}: {a.steps} vs {2 * a.steps} steps "
              f"quasienergy shift median {np.median(dmin):.3g} MHz, 99% {np.quantile(dmin, .99):.3g}, "
              f"max {dmin.max():.3g} MHz  ({t1:.1f}s per eta at {a.steps}, K={K})", flush=True)


def deltas_of(a):
    ds = M.parse_deltas(a.deltas)
    i, n = (int(x) for x in a.shard.split("/"))
    return ds[i::n]


def cmd_props(a):
    import jax
    root = sub(a.outdir, a.qubit_levels, a.levels)
    os.makedirs(os.path.join(root, "U"), exist_ok=True)
    etas = np.linspace(0.0, a.eta_max, a.n_eta)
    for d in deltas_of(a):
        npz = M.path_for(root, a.levels, d)
        u = os.path.join(root, "U", f"d{d:+.0f}.npy")
        if os.path.exists(npz) or os.path.exists(u):
            continue
        t = time.time()
        U, K = gpu_propagators(model(d, a.qubit_levels, a.levels), etas, a.steps,
                               batch=a.batch, device=jax.devices()[0])
        np.save(u[:-4] + ".tmp.npy", U)
        os.replace(u[:-4] + ".tmp.npy", u)
        print(f"[props {a.shard}] delta={d:+.0f} MHz K={K} {time.time() - t:.0f}s", flush=True)


def track_one(job):
    from snail_solver import floquet as F
    d, q, L, eta_max, n_eta, steps, root = job
    u = os.path.join(root, "U", f"d{d:+.0f}.npy")
    out = M.path_for(root, L, d)
    Us = np.load(u, mmap_mode="r")
    m = model(d, q, L)
    etas = np.linspace(0.0, eta_max, n_eta)
    tr = F.track(m, etas, n_steps=steps, weights_on=WATCH, diabatic_of=WATCH,
                 propagator=lambda n, _e: np.array(Us[n]), columns_of=COLUMNS)
    keys = [F.key(o) for o in WATCH]
    ckeys = [F.key(o) for o in COLUMNS]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp, delta_MHz=d, levels=L, qubit_levels=q, n_steps=steps, w_p_GHz=tr["w_p_GHz"],
        eta=tr["eta"], labels=np.array(tr["labels"]), watch=np.array(keys),
        eps_GHz=tr["eps_GHz"], own_weight=tr["own_weight"].astype(np.float32),
        step_overlap=tr["step_overlap"].astype(np.float32),
        weights=np.stack([tr["weights"][k] for k in keys]).astype(np.float32),
        diabatic_GHz=np.stack([tr["diabatic_GHz"][k] for k in keys]),
        spread_GHz=np.stack([tr["spread_GHz"][k] for k in keys]),
        captured=np.stack([tr["captured"][k] for k in keys]),
        column_keys=np.array(ckeys),
        columns=np.stack([tr["columns"][k] for k in ckeys]).astype(np.float32))
    os.replace(tmp, out)
    del Us
    os.remove(u)
    return d


def cmd_track(a):
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
    root = sub(a.outdir, a.qubit_levels, a.levels)
    todo = [d for d in M.parse_deltas(a.deltas) if not os.path.exists(M.path_for(root, a.levels, d))]
    print(f"track: {len(todo)} detunings to do", flush=True)
    running = {}
    with ProcessPoolExecutor(a.workers) as ex:
        while todo or running:
            for d in list(todo):
                if os.path.exists(os.path.join(root, "U", f"d{d:+.0f}.npy")):
                    todo.remove(d)
                    running[ex.submit(track_one, (d, a.qubit_levels, a.levels, a.eta_max,
                                                  a.n_eta, a.steps, root))] = d
            if not running:
                time.sleep(30)
                continue
            done, _ = wait(list(running), timeout=30, return_when=FIRST_COMPLETED)
            for f in done:
                d = running.pop(f)
                f.result()
                print(f"[track] delta={d:+.0f} MHz done ({len(todo)} waiting, "
                      f"{len(running)} running)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "props", "track"))
    ap.add_argument("target", help="OUTDIR, or DELTA_MHZ for check")
    ap.add_argument("--qubit-levels", type=int, default=10)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--deltas", default="-250:250:51")
    ap.add_argument("--eta-max", type=float, default=1.5)
    ap.add_argument("--n-eta", type=int, default=201)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    a.outdir = a.target
    {"check": cmd_check, "props": cmd_props, "track": cmd_track}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
