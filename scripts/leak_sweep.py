"""Uncalibrated leakage sweep: one pulse per (w_p, |eta|_pk) on the exact solver.

A screen for spectator resonances across the whole pump band, to be followed up with
the Floquet map (floquet_wide_map.py) on whatever peaks it shows. Per point: the 1 MHz-
wide scan's device on branch "above" (w_b = w_a + w_p), the scan's pulse (sine_power,
m = 3, no plateau) at t_g = t_g0(|eta|_pk) = nominal_t_g, amp_scale 1, no carrier
offset, no chirp, no DRAG -- nothing calibrated.

A device with an ``exact_snail`` block (scripts/fit_exact_snail.py) is solved with the
exact SNAIL potential (snail_solver/exact_coupler.py) instead of the g_n series.

Leakage is measured in the DRESSED basis: the four computational states are the
zero-pump eigenstates of H(0) with the most weight on |000>, |100>, |010>, |110> (mode
order A, B, coupler). The bare-Fock leakage the scans report carries a static floor
(4.5-5.2e-3 at 278 ns with the pump OFF, oscillating in t_g) from that dressing; this one
is zero without a pump, so what is left is the drive's. Per point (one JSON line):

    leak          1 - Tr(U^dag U)/4 on the dressed 4x4 block (U, columns = inputs)
    leak_in       per input [000, 100, 010, 110]: population ending outside the block
    transfer      |<010~|U|100~>|^2, the swap
    F_avg         leakage-aware iSWAP fidelity of U, virtual Z fitted (as the scans)
    top_max       max over the pulse and inputs of the population in the top coupler
                  level -- a truncation flag (the 9-level cutoff is in doubt above ~1e-3)
    n_c_max       max over the pulse and inputs of the mean coupler occupation

Usage:  [LEAK_DEVICE=device.json] leak_sweep.py OUT [--wp LO:HI:STEP[,LO:HI:STEP...]] [--etas 1,1.4,1.8,2.2,2.6] [--levels 9] [--shard i/n]
                      [--workers N]
Results: OUT/s<i>of<n>.jsonl, appended as points finish; a re-run skips done points.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

FLOOR_GHZ = 0.005
# LEAK_DEVICE overrides it (e.g. the Kerr-free g4 copy, results/models/kerrfree_2026-11-04)
DEVICE = os.environ.get("LEAK_DEVICE", "results/floquet/floquet_wide_2026-10-28/device.json")
COMP = ((0, 0), (1, 0), (0, 1), (1, 1))          # (A, B) of |000>, |100>, |010>, |110>
LEVELS = 9                                       # coupler levels (default)


def device():
    d = json.load(open(DEVICE))
    dev = dict(d["device"])
    dev["min_detuning_GHz"] = FLOOR_GHZ
    dev["envelope"], dev["envelope_m"] = "sine_power", 3
    return dev, d["branch"]


def dressed_comp(cpl, H0):
    """Columns: the eigenvectors of H0 with the most weight on each bare comp state."""
    _vals, vecs = np.linalg.eigh(H0)
    out = []
    for a, b in COMP:
        occ = [0] * cpl.n_modes
        occ[0], occ[1] = a, b
        i = cpl.fock_index(occ)
        k = int(np.argmax(np.abs(vecs[i, :]) ** 2))
        v = vecs[:, k]
        out.append(v * np.exp(-1j * np.angle(v[i])))       # real-positive on its own state
    return np.stack(out, axis=1)


def point(job, channels=None):
    """One pulse; `channels` (DragChannel list) adds DRAG via floquet_drag.attach."""
    import qutip as qt
    from snail_solver.device_utils import build_coupler
    from snail_solver.floquet import model_from_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    from snail_solver.zhou_coupler import ZhouCoupler
    wp, eta, levels = job
    t0 = time.time()
    dev, branch = device()
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels)
    t_g = float(nominal_t_g(cfg, eta))
    cpl, w_p, pk = build_coupler(cfg, t_g, 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    if channels:
        from snail_solver.floquet_drag import attach
        attach(cpl, channels)
    exact = dev.get("exact_snail")
    if exact:                       # the exact SNAIL potential (exact_coupler.py)
        from snail_solver.exact_coupler import ExactSnailCoupler, params_from_dict
        cpl = ExactSnailCoupler.from_zhou(cpl, params_from_dict(exact))
    H = cpl.to_qutip_hamiltonian()
    # The solver runs in the interaction picture of H_lin = sum_i w_i n_i, so the
    # dressed states come from the LAB static Hamiltonian H_lin + anharm + sum g_n Xs^n
    # (the Floquet model's A_0 at |eta| = 0); in the frame they are e^{i H_lin t}|d>.
    lin = np.real(np.diag(sum(cpl.omega[m] * (cpl.ad_ops[m] @ cpl.a_ops[m])
                              for m in range(cpl.n_modes))))
    if exact:
        H_static = cpl.static_hamiltonian()
    else:
        m = model_from_coupler(cpl, w_p)
        P = np.eye(m.H0.shape[0], dtype=complex)
        H_static = m.H0.copy()
        for k in range(1, max(m.g_n) + 1):
            P = P @ m.Xs
            H_static = H_static + m.g_n.get(k, 0.0) * P
    D = dressed_comp(cpl, H_static)
    dims = list(cpl.dims)
    occ_c = np.array([np.unravel_index(i, dims)[2] for i in range(int(np.prod(dims)))])
    top = occ_c == dims[2] - 1
    opts = cpl._qutip_options(1e-10, 1e-8, 500000)
    n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1  # as _sesolve_final
    tlist = np.linspace(0.0, t_g, n_out)
    U = np.zeros((4, 4), dtype=complex)
    leak_in, top_max, nc_max = [], 0.0, 0.0
    for col in range(4):
        psi0 = qt.Qobj(D[:, col].reshape(-1, 1), dims=[dims, [1] * len(dims)])
        res = qt.sesolve(H, psi0, tlist, options=opts)
        S = np.stack([s.full().ravel() for s in res.states])   # (t, dim)
        P = np.abs(S) ** 2
        top_max = max(top_max, float(P[:, top].sum(axis=1).max()))
        nc_max = max(nc_max, float((P @ occ_c).max()))
        U[:, col] = D.conj().T @ (np.exp(-1j * lin * t_g) * S[-1])   # back to the lab
        leak_in.append(float(1.0 - np.sum(np.abs(U[:, col]) ** 2)))
    F, leak = ZhouCoupler._iswap_fidelity_from_U(U, True)
    return {"w_p_GHz": round(wp, 6), "eta": eta, "levels": levels, "eta_peak": round(float(pk), 5),
            "t_g_ns": round(t_g, 4), "leak": leak, "leak_in": leak_in,
            "transfer": float(abs(U[2, 1]) ** 2), "F_avg": F,
            "top_max": top_max, "n_c_max": nc_max,
            "U_re": U.real.round(8).tolist(), "U_im": U.imag.round(8).tolist(),
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--wp", default="0.010:2.500:0.001",
                    help="LO:HI:STEP in GHz; several ranges comma-separated")
    ap.add_argument("--etas", default="1,1.4,1.8,2.2,2.6")
    ap.add_argument("--levels", type=int, default=LEVELS, help="coupler levels")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    wps = []
    for rng in a.wp.split(","):
        lo, hi, step = (float(x) for x in rng.split(":"))
        wps += list(np.round(lo + step * np.arange(int(round((hi - lo) / step)) + 1), 6))
    wps = sorted(set(wps))
    etas = [float(x) for x in a.etas.split(",")]
    i, n = (int(x) for x in a.shard.split("/"))
    # strided over the flat list so every shard gets the same mix of pulse lengths
    jobs = [(float(w), e, a.levels) for w in wps for e in etas][i::n]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"s{i}of{n}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((round(r["w_p_GHz"], 6), r["eta"]))
    todo = [j for j in jobs if (round(j[0], 6), j[1]) not in done]
    # longest pulses (weakest drive) first so they don't straggle
    todo.sort(key=lambda j: j[1])
    print(f"shard {i}/{n}: {len(jobs)} points, {len(todo)} to run on {a.workers} workers",
          flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as f:
        futs = {ex.submit(point, j): j for j in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            j = futs[fu]
            try:
                r = fu.result()
            except Exception as e:                       # keep going; log and skip
                print(f"[{k}/{len(todo)}] w_p={j[0]:.3f} eta={j[1]} FAILED: {e!r}", flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{k}/{len(todo)}] w_p={r['w_p_GHz']:.3f} eta={r['eta']} "
                  f"leak={r['leak']:.2e} transfer={r['transfer']:.3f} top={r['top_max']:.1e} "
                  f"{r['seconds']:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    main()
