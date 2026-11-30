"""Three-qubit version of leak_sweep_gpu.py: the gate pair (a, b) plus a third qubit as a spectator.

One device = qubit a (fixed), qubit b (set by w_p through the device's branch, as in every
leak sweep), the coupler, and a spectator transmon at a FIXED absolute frequency (4th mode,
build_coupler(spec_abs_GHz=...): participation lam_b, spec_levels levels, anharm_spec_GHz).
The spectator starts in |0>. Everything else is exactly leak_sweep_gpu.prepare / run_batch:
same pulse (uncalibrated sin^3, nominal t_g), same transmon-quartic wrapping, same dressed
computational columns (now |a b 0_c 0_spec>), same CF4 GPU runner.

The 3-qubit study (2026-11-30): q1 = 3.5, q2 = 3.8 GHz, q3 swept. For each q3 two gates:
  gate "13": a = q1 (3.5), b = q3, spectator q2 (3.8); w_p = q3 - 3.5      (branch above)
  gate "23": a = q2 (3.8), b = q3, spectator q1 (3.5); w_p = |q3 - 3.8|    (above / below)

JOBS.json: {"eta", "levels", "groups": [{"device", "out", "wp": [...], "spec_GHz": 3.8,
"gate": "13"}, ...]}. Rows append to OUT/s<i>of<n>gpu.jsonl with the leak_sweep_gpu keys plus

    gate, w_a_GHz, w3_GHz (= q3 = w_b), spec_GHz
    spec_exc   per input [000, 100, 010, 110]: leaked population (outside the dressed block)
               with the spectator excited
    leak_cpl   per input: leaked population with the spectator in |0> (coupler / pair leakage)
               spec_exc + leak_cpl = leak_in exactly

    leak_sweep_3q_gpu.py --jobs JOBS.json --shard i[,j,...]/n [--batch 32] [--cr 0.3]
    leak_sweep_3q_gpu.py --validate      (one point: GPU vs QuTiP sesolve of the same H)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leak_sweep_gpu as G          # noqa: E402  (done_points, make_runner)


def prepare(device_path, wp, eta, levels, spec_GHz):
    """leak_sweep_gpu.prepare with the spectator mode added."""
    import leak_sweep as L
    L.DEVICE = device_path
    from snail_solver.device_utils import build_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    from snail_solver.transmon_quartic_coupler import TransmonQuarticCoupler
    dev, branch = L.device()
    if not dev.get("transmon_quartic"):
        raise ValueError("the 3-qubit sweep is written for transmon_quartic devices")
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels)
    t_g = float(nominal_t_g(cfg, eta))
    cpl, w_p, pk = build_coupler(cfg, t_g, 1.0, 0.0, spec_abs_GHz=float(spec_GHz))
    cpl = TransmonQuarticCoupler.from_zhou(cpl)
    assert cpl.n_modes == 4 and cpl.coupler_index == 2
    lin = np.real(np.diag(sum(cpl.omega[m] * (cpl.ad_ops[m] @ cpl.a_ops[m])
                              for m in range(cpl.n_modes))))
    D = L.dressed_comp(cpl, cpl.static_hamiltonian())
    wa, wb = cfg["qubit_freqs_GHz"]
    return dict(cpl=cpl, t_g=t_g, pk=float(pk), lin=lin, D=D, wp=wp, w_a=float(wa),
                w_b=float(wb), spec=float(spec_GHz))


def evolve(preps, cr):
    """GPU propagation of the batch; returns (Psi, top_max, n_c_max, steps) in the frame of
    leak_sweep_gpu.run_batch (interaction picture of the linear part)."""
    import jax
    import jax.numpy as jnp
    from snail_solver import jax_engine as J
    c0 = preps[0]["cpl"]
    eng = J.build_engine(c0)
    t_g = preps[0]["t_g"]
    e = J.build_engine(preps[-1]["cpl"])
    assert abs(preps[-1]["t_g"] - t_g) < 1e-12
    assert e.val.shape == eng.val.shape and np.allclose(e.val, eng.val, rtol=0, atol=1e-14)
    assert np.array_equal(e.row, eng.row) and np.array_equal(e.M, eng.M)
    omegas = np.stack([p["cpl"].frequency_vector() for p in preps])
    max_Omega = max(float(np.abs(eng.M @ om).max()) for om in omegas)
    n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1
    n_seg = n_out - 1
    n_steps = int(np.ceil(t_g * max_Omega / cr))
    steps_per_seg = int(np.ceil(n_steps / n_seg))
    _, order, sq = eng.step_plan(t_g, eng.omega_vec0, None, cr, n_seg * steps_per_seg)
    dims = list(c0.dims)
    occ_c = np.array([np.unravel_index(i, dims)[2] for i in range(int(np.prod(dims)))])
    top = (occ_c == dims[2] - 1).astype(float)
    fp = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in
                               (eng.M, eng.term, eng.row, eng.col, eng.val, eng.H_anh,
                                eng.n_pos, eng.n_neg))).hexdigest()
    key = (fp, t_g, n_seg, steps_per_seg, order, sq, len(preps))
    if evolve.cache.get("key") != key:
        evolve.cache = {"key": key, "f": G.make_runner(eng, t_g, n_seg, steps_per_seg, order,
                                                       sq, occ_c, top)}
    pp = [J._to_jax(J.pulse_params(p["cpl"])) for p in preps]
    params = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *pp)
    Psi0 = jnp.asarray(np.stack([p["D"] for p in preps]))
    Psi, tm, nm = evolve.cache["f"](jnp.asarray(omegas), params, Psi0)
    return np.asarray(Psi), np.asarray(tm), np.asarray(nm), n_seg * steps_per_seg


evolve.cache = {}


def rows_from(preps, Psi, tm, nm, steps, eta, levels, gate, sec):
    from snail_solver.zhou_coupler import ZhouCoupler
    rows = []
    for k, p in enumerate(preps):
        cpl, t_g = p["cpl"], p["t_g"]
        lab = np.exp(-1j * p["lin"] * t_g)[:, None] * Psi[k]          # (dim, 4)
        U = p["D"].conj().T @ lab
        leak_in = [float(1.0 - np.sum(np.abs(U[:, c]) ** 2)) for c in range(4)]
        F, leak = ZhouCoupler._iswap_fidelity_from_U(U, True)
        # split the leaked part (the component orthogonal to the dressed block) by the
        # spectator's bare occupation (mode 3): the two lists add up to leak_in exactly
        out_vec = np.abs(lab - p["D"] @ U) ** 2
        occ = np.array(np.unravel_index(np.arange(cpl.dim), cpl.dims)).T
        spec_exc = [float(out_vec[occ[:, 3] > 0, c].sum()) for c in range(4)]
        leak_cpl = [float(out_vec[occ[:, 3] == 0, c].sum()) for c in range(4)]
        rows.append({"gate": gate, "w_a_GHz": p["w_a"], "w3_GHz": round(p["w_b"], 6),
                     "spec_GHz": p["spec"], "w_p_GHz": round(p["wp"], 6), "eta": eta,
                     "levels": levels, "eta_peak": round(p["pk"], 5), "t_g_ns": round(t_g, 4),
                     "leak": leak, "leak_in": leak_in, "spec_exc": spec_exc,
                     "leak_cpl": leak_cpl, "transfer": float(abs(U[2, 1]) ** 2), "F_avg": F,
                     "top_max": float(tm[k]), "n_c_max": float(nm[k]),
                     "U_re": U.real.round(8).tolist(), "U_im": U.imag.round(8).tolist(),
                     "seconds": round(sec, 2), "engine": "jax", "jax_steps": steps})
    return rows


def validate(device, wp, spec, eta=2.0, levels=16):
    """GPU final states vs QuTiP sesolve of the same TransmonQuarticCoupler H."""
    import jax
    import qutip as qt
    jax.config.update("jax_enable_x64", True)
    p = prepare(device, wp, eta, levels, spec)
    t0 = time.time()
    Psi, tm, nm, steps = evolve([p], 0.3)
    print(f"GPU {time.time() - t0:.1f}s, {steps} steps")
    H = p["cpl"].to_qutip_hamiltonian()
    dims = [list(p["cpl"].dims), [1] * 4]
    t0 = time.time()
    ref = np.stack([qt.sesolve(H, qt.Qobj(p["D"][:, c], dims=dims), [0.0, p["t_g"]],
                               options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 1000000})
                    .states[-1].full().ravel() for c in range(4)], axis=1)
    print(f"QuTiP {time.time() - t0:.1f}s")
    err = np.max(np.abs(Psi[0] - ref))
    r = rows_from([p], Psi, tm, nm, steps, eta, levels, "val", 0.0)[0]
    lab = np.exp(-1j * p["lin"] * p["t_g"])[:, None] * ref
    Uref = p["D"].conj().T @ lab
    print(f"w_p {wp} spec {spec}: max |Psi_gpu - Psi_qutip| = {err:.2e}; leak gpu {r['leak']:.6f}, "
          f"transfer gpu {r['transfer']:.6f} qutip {abs(Uref[2, 1]) ** 2:.6f}; spec_exc {r['spec_exc']}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cr", type=float, default=0.3)
    ap.add_argument("--validate", nargs=3, metavar=("DEVICE", "WP", "SPEC"))
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    if a.validate:
        validate(a.validate[0], float(a.validate[1]), float(a.validate[2]))
        return
    spec = json.load(open(a.jobs))
    eta, levels = float(spec["eta"]), int(spec["levels"])
    idx, n = a.shard.split("/")
    n = int(n)
    idx = [int(x) for x in idx.split(",")]
    i = idx[0]
    jobs = []                         # shard the FULL list first, then skip done points
    for g in spec["groups"]:
        jobs += [(g["device"], g["out"], float(w), float(g["spec_GHz"]), g["gate"])
                 for w in g["wp"]]
    jobs = [j for k, j in enumerate(jobs) if k % n in idx]
    done = {out: G.done_points(out) for out in {j[1] for j in jobs}}
    jobs = [j for j in jobs if round(j[2], 6) not in done[j[1]]]
    print(f"shards {idx}/{n} on {jax.devices()}: {len(jobs)} points to run", flush=True)
    t_start, ndone = time.time(), 0
    by = {}
    for dev, out, w, sp, gate in jobs:
        by.setdefault((dev, out, sp, gate), []).append(w)
    for (dev, out, sp, gate), wps in by.items():
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"s{i}of{n}gpu.jsonl")
        nb = -(-len(wps) // a.batch)
        bs = -(-len(wps) // nb)
        for b0 in range(0, len(wps), bs):
            chunk = wps[b0:b0 + bs]
            chunk = chunk + [chunk[-1]] * (bs - len(chunk))
            preps = [prepare(dev, w, eta, levels, sp) for w in chunk]
            t0 = time.time()
            Psi, tm, nm, steps = evolve(preps, a.cr)
            rows = rows_from(preps, Psi, tm, nm, steps, eta, levels, gate,
                             (time.time() - t0) / len(preps))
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
