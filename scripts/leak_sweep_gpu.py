"""GPU twin of leak_sweep.py: the same uncalibrated-pulse rows, propagated by the batched
jax_engine (CF4 Magnus, f64) instead of four QuTiP sesolve runs per point.

Per point it builds exactly what leak_sweep.point builds (same device(), config_at_wp,
nominal_t_g, build_coupler, dressed computational columns D from the lab static
Hamiltonian, the same output time grid for top_max / n_c_max), then evolves the (dim, 4)
block D on the GPU, batched over w_p. Same row keys as leak_sweep.py, plus
"engine": "jax". Requires jax_engine with the SinePowerRamp shape fix (2026-11-11);
validated against stored QuTiP rows (see results/g4_scan/kf_g4_scan_eta2_2026-11-10/README.md).

Jobs are (device, w_p) pairs; one process per GPU, strided shard of the job list:

    leak_sweep_gpu.py --jobs JOBS.json --shard i[,j,...]/n [--batch 64] [--cr 0.3]

--shard takes several indices so a full GPU can carry k shares and a MIG slice one.
--cr 0.3 (max|Omega| dt) matched the stored QuTiP rows to <= 2e-6 (0.1: <= 1.2e-6).

A device with "transmon_quartic": true (or {"cross_participations": {"0,1": c}}) is wrapped
in snail_solver.transmon_quartic_coupler.TransmonQuarticCoupler (full hybridized transmon
quartic), and its dressed states come from that class's static_hamiltonian().

A group may carry "chirps": {"<w_p %.3f>": [Legendre coeffs, GHz]} -- a per-point pump chirp
(as the calibration's chirp_coeffs_GHz); a batch must be all-chirped or all-unchirped.

JOBS.json: {"eta": 2.0, "levels": 16, "groups": [{"device": ".../device.json",
"out": "DIR", "wp": [..]}, ...]}. Rows append to DIR/s<i>of<n>gpu.jsonl (plot_kf_g4_scan.py
and the skip check glob DIR/s*of*.jsonl, so CPU and GPU rows mix freely); points already
present in any DIR/s*of*.jsonl are skipped.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def done_points(out):
    s = set()
    for f in glob.glob(os.path.join(out, "s*of*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                s.add(round(r["w_p_GHz"], 6))
    return s


def prepare(device_path, wp, eta, levels, chirp=None):
    """Everything leak_sweep.point computes before its sesolve loop."""
    import leak_sweep as L
    L.DEVICE = device_path
    from snail_solver.device_utils import build_coupler
    from snail_solver.floquet import model_from_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    dev, branch = L.device()
    if dev.get("exact_snail"):
        raise NotImplementedError("exact_snail devices are not supported by jax_engine")
    chirp = [float(c) for c in (chirp or [])]
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels, chirp_coeffs_GHz=chirp)
    t_g = float(nominal_t_g(cfg, eta))
    cpl, w_p, pk = build_coupler(cfg, t_g, 1.0, 0.0, None, None, chirp_coeffs_GHz=chirp)
    tq = dev.get("transmon_quartic")
    if tq:                          # full hybridized transmon quartic (transmon_quartic_coupler.py)
        from snail_solver.transmon_quartic_coupler import TransmonQuarticCoupler
        opts = tq if isinstance(tq, dict) else {}
        cross = {tuple(int(x) for x in k.split(",")): v
                 for k, v in (opts.get("cross_participations") or {}).items()}
        cpl = TransmonQuarticCoupler.from_zhou(cpl, cross_participations=cross)
    lin = np.real(np.diag(sum(cpl.omega[m] * (cpl.ad_ops[m] @ cpl.a_ops[m])
                              for m in range(cpl.n_modes))))
    if hasattr(cpl, "static_hamiltonian"):
        H_static = cpl.static_hamiltonian()
    else:
        m = model_from_coupler(cpl, w_p)
        P = np.eye(m.H0.shape[0], dtype=complex)
        H_static = m.H0.copy()
        for k in range(1, max(m.g_n) + 1):
            P = P @ m.Xs
            H_static = H_static + m.g_n.get(k, 0.0) * P
    D = L.dressed_comp(cpl, H_static)
    return dict(cpl=cpl, t_g=t_g, pk=float(pk), lin=lin, D=D, wp=wp)


def make_runner(eng, t_g, n_seg, steps_per_seg, order, sq, occ_c, top):
    import jax
    import jax.numpy as jnp
    from snail_solver import jax_engine as J
    dt = t_g / (n_seg * steps_per_seg)
    occ_c = jnp.asarray(occ_c, dtype=float)
    top = jnp.asarray(top, dtype=float)

    def one(omega, params, Psi0):
        def H_at(t):
            return J._dense_H(eng, t, omega, params, jnp)

        def step(Psi, t0):
            H1 = H_at(t0 + J._CF4_NODES[0] * dt)
            H2 = H_at(t0 + J._CF4_NODES[1] * dt)
            for w1, w2 in J._CF4_W:
                Psi = J._expm_taylor(-1j * (w1 * H1 + w2 * H2) * dt, order, sq, jnp) @ Psi
            return Psi, None

        def stats(Psi):
            Pp = jnp.abs(Psi) ** 2                       # (dim, 4)
            return jnp.max(top @ Pp), jnp.max(occ_c @ Pp)

        def seg(carry, s):
            Psi, tm, nm = carry
            ts = (s * steps_per_seg + jnp.arange(steps_per_seg)) * dt
            Psi, _ = jax.lax.scan(step, Psi, ts)
            a, b = stats(Psi)
            return (Psi, jnp.maximum(tm, a), jnp.maximum(nm, b)), None

        a0, b0 = stats(Psi0)
        (Psi, tm, nm), _ = jax.lax.scan(seg, (Psi0, a0, b0), jnp.arange(n_seg))
        return Psi, tm, nm

    return jax.jit(jax.vmap(one))


def run_batch(preps, eta, levels, cr):
    import jax.numpy as jnp
    from snail_solver import jax_engine as J
    from snail_solver.zhou_coupler import ZhouCoupler
    c0 = preps[0]["cpl"]
    eng = J.build_engine(c0)
    t_g = preps[0]["t_g"]
    # the batch shares ONE structure and pulse spec: check it really is shared
    for p in (preps[-1],):
        e = J.build_engine(p["cpl"])
        assert abs(p["t_g"] - t_g) < 1e-12
        assert e.val.shape == eng.val.shape and np.allclose(e.val, eng.val, rtol=0, atol=1e-14)
        assert np.array_equal(e.row, eng.row) and np.array_equal(e.M, eng.M)
        assert np.allclose(e.H_anh, eng.H_anh, atol=1e-14)
        assert e.spec["tones"][0]["prefactor"] == eng.spec["tones"][0]["prefactor"]
        assert e.spec["tones"][0]["kind"] == eng.spec["tones"][0]["kind"]
    omegas = np.stack([p["cpl"].frequency_vector() for p in preps])
    max_Omega = max(float(np.abs(eng.M @ om).max()) for om in omegas)
    n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1        # as leak_sweep.point
    n_seg = n_out - 1
    n_steps = int(np.ceil(t_g * max_Omega / cr))
    steps_per_seg = int(np.ceil(n_steps / n_seg))
    _, order, sq = eng.step_plan(t_g, eng.omega_vec0, None, cr, n_seg * steps_per_seg)
    dims = list(c0.dims)
    occ_c = np.array([np.unravel_index(i, dims)[2] for i in range(int(np.prod(dims)))])
    top = (occ_c == dims[2] - 1).astype(float)
    # The compiled runner bakes in THIS engine's operators (eng.M/val/H_anh are trace-time
    # constants), so the cache key must identify them, not just the shapes. Before
    # 2026-11-12 it held only shapes, and a later batch with a different g4 (same shapes)
    # silently reused an earlier g4's Hamiltonian.
    import hashlib
    fp = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in
                               (eng.M, eng.term, eng.row, eng.col, eng.val, eng.H_anh,
                                eng.n_pos, eng.n_neg))).hexdigest()
    key = (fp, t_g, n_seg, steps_per_seg, order, sq, len(preps))
    if run_batch.cache.get("key") != key:
        run_batch.cache = {"key": key, "f": make_runner(eng, t_g, n_seg, steps_per_seg, order,
                                                         sq, occ_c, top)}
    f = run_batch.cache["f"]
    pp = [J._to_jax(J.pulse_params(p["cpl"])) for p in preps]
    import jax
    params = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *pp)
    Psi0 = jnp.asarray(np.stack([p["D"] for p in preps]))
    t0 = time.time()
    Psi, tm, nm = f(jnp.asarray(omegas), params, Psi0)
    Psi, tm, nm = np.asarray(Psi), np.asarray(tm), np.asarray(nm)
    sec = (time.time() - t0) / len(preps)
    rows = []
    for k, p in enumerate(preps):
        U = p["D"].conj().T @ (np.exp(-1j * p["lin"] * t_g)[:, None] * Psi[k])
        leak_in = [float(1.0 - np.sum(np.abs(U[:, c]) ** 2)) for c in range(4)]
        F, leak = ZhouCoupler._iswap_fidelity_from_U(U, True)
        rows.append({"w_p_GHz": round(p["wp"], 6), "eta": eta, "levels": levels,
                     "eta_peak": round(p["pk"], 5), "t_g_ns": round(t_g, 4), "leak": leak,
                     "leak_in": leak_in, "transfer": float(abs(U[2, 1]) ** 2), "F_avg": F,
                     "top_max": float(tm[k]), "n_c_max": float(nm[k]),
                     "U_re": U.real.round(8).tolist(), "U_im": U.imag.round(8).tolist(),
                     "seconds": round(sec, 2), "engine": "jax",
                     "jax_steps": n_seg * steps_per_seg})
    return rows


run_batch.cache = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cr", type=float, default=0.3, help="carrier resolution max|Omega| dt")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    spec = json.load(open(a.jobs))
    eta, levels = float(spec["eta"]), int(spec["levels"])
    idx, n = a.shard.split("/")
    n = int(n)
    idx = [int(x) for x in idx.split(",")]
    i = idx[0]
    # Shard the FULL job list first, then drop points already done. (Filtering first made the
    # strided partition depend on which rows each box could see: boxes with different local
    # rows dealt different lists, so points were run twice or by nobody -- 2026-11-16.)
    jobs = []
    for g in spec["groups"]:
        jobs += [(g["device"], g["out"], float(w), (g.get("chirps") or {}).get(f"{float(w):.3f}"))
                 for w in g["wp"]]
    jobs = [j for k, j in enumerate(jobs) if k % n in idx]
    done = {out: done_points(out) for out in {j[1] for j in jobs}}
    jobs = [j for j in jobs if round(j[2], 6) not in done[j[1]]]
    print(f"shards {idx}/{n} on {jax.devices()}: {len(jobs)} points to run", flush=True)
    t_start, ndone = time.time(), 0
    by = {}
    chirp_of = {}
    for dev, out, w, ch in jobs:
        by.setdefault((dev, out), []).append(w)
        chirp_of[(dev, out, round(w, 6))] = ch
    for (dev, out), wps in by.items():
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"s{i}of{n}gpu.jsonl")
        nb = -(-len(wps) // a.batch)
        bs = -(-len(wps) // nb)                  # even chunks: little padding, few shapes
        for b0 in range(0, len(wps), bs):
            chunk = wps[b0:b0 + bs]
            chunk = chunk + [chunk[-1]] * (bs - len(chunk))
            preps = [prepare(dev, w, eta, levels, chirp_of.get((dev, out, round(w, 6))))
                     for w in chunk]
            rows = run_batch(preps, eta, levels, a.cr)
            seen = set()
            with open(path, "a") as fh:
                for r in rows:
                    if r["w_p_GHz"] in seen:
                        continue
                    seen.add(r["w_p_GHz"])
                    fh.write(json.dumps(r) + "\n")
            ndone += len(seen)
            el = time.time() - t_start
            print(f"[{ndone}/{len(jobs)}] {os.path.basename(out)} w_p {chunk[0]:.3f}..{chunk[-1]:.3f} "
                  f"{el / ndone:.2f} s/pt  eta {el / ndone * (len(jobs) - ndone) / 3600:.1f} h",
                  flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
