"""Floquet follow-up of every peak of the uncalibrated leakage sweep (leak_sweep.py).

Per peak (w_p, |eta|_pk, worst input i from peaks.csv), on the sweep's device, level
count and pulse:

1. Destination. The exact pulse is replayed from the dressed input |i~> (as
   leak_sweep.point does) and the part of the final state outside the dressed
   computational block is resolved on bare Fock states: the leading PARTNERS states
   f and their share of the leaked population.
2. Floquet. `floquet.track` follows the windowed diabatic quasienergies of i and of each
   partner f in constant |eta| from 0 to ETA_REACH * |eta|_pk (N_ETA points, STEPS per
   period; 500 is within ~1 kHz of 4000 at 24 levels, |eta| = 1). For each f the pump
   count k is the integer that brings the dressed beat
        Delta_k(|eta|) = E_f - E_i - k w_p
   closest to zero anywhere on the ramp, and from Delta_k come
        Delta0, Delta_pk     the beat at zero drive and at the pulse peak (MHz)
        sweep                Delta_pk - Delta0: the Stark sweep the pulse drags it through
        min_abs, eta_at_min  closest approach on the ramp
        eta_star, kind       floquet.resonance: "cross" (sign change), "avoided", "none"
        captured_min         least weight the 150 MHz window holds on i or f -- below
                             ~0.5 the state is spread and Delta is not meaningful
3. A verdict (heuristic, see the README of the run):
        chirp       crossed on the ramp (the beat changes sign at eta_star): the drive's
                    Stark shift drags it through zero, and a chirp of the pump by
                    ~ -Delta/k around eta_star can hold it off (chirp_MHz = max |Delta|/k
                    over the ramp before the crossing, the pump excursion that suffices)
        resonant    |Delta0| < GAP_MHZ and |sweep| < SWEPT_MHZ: on the resonance at every
                    drive -- only moving w_p helps
        drag        not crossed, |sweep| < SWEPT_MHZ, min |Delta| within the pulse
                    bandwidth (4/t_g): a fixed off-resonant tail, the case the DRAG
                    quadrature (beat Delta, n_pump k) is built for
        diffuse     (whole peak) the leading partner holds < DIFFUSE of the leak, or its
                    captured_min < 0.5: no single two-level process to steer
        unclear     anything else

Usage:  floquet_peaks.py OUT PEAKS_CSV [--levels 24] [--shard i/n] [--workers N]
Results: OUT/s<i>of<n>.jsonl, one line per peak; a re-run skips done peaks.
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leak_sweep as L  # noqa: E402

INPUTS = {"000": (0, 0, 0), "100": (1, 0, 0), "010": (0, 1, 0), "110": (1, 1, 0)}
PARTNERS = 3
ETA_REACH = 1.05
N_ETA = 81
STEPS = 500
GAP_MAX_GHZ = 0.05
SWEPT_MHZ = 10.0
GAP_MHZ = 2.0
DIFFUSE = 0.4


def destination(cpl, H, D, lin, t_g, col, n_top):
    """Bare Fock states holding the leaked part of the final state from dressed input
    `col`: [(key, share of the leak)], and the leak itself."""
    import qutip as qt
    dims = list(cpl.dims)
    opts = cpl._qutip_options(1e-10, 1e-8, 500000)
    tlist = np.linspace(0.0, t_g, int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1)
    psi0 = qt.Qobj(D[:, col].reshape(-1, 1), dims=[dims, [1] * len(dims)])
    psi = qt.sesolve(H, psi0, tlist, options=opts).states[-1].full().ravel()
    psi = np.exp(-1j * lin * t_g) * psi                   # back to the lab
    out = psi - D @ (D.conj().T @ psi)
    p = np.abs(out) ** 2
    leak = float(p.sum())
    order = np.argsort(p)[::-1][:n_top]
    keys = ["".join(map(str, np.unravel_index(int(j), dims))) for j in order]
    return [(k, float(p[j] / leak)) for k, j in zip(keys, order)], leak


def beat_summary(tr, i_key, f_key, w_p):
    from snail_solver import floquet as F
    etas = np.asarray(tr["eta"])
    di = np.asarray(tr["diabatic_GHz"][i_key])
    df = np.asarray(tr["diabatic_GHz"][f_key])
    raw = df - di
    ks = np.arange(np.floor(raw.min() / w_p) - 1, np.ceil(raw.max() / w_p) + 2)
    k = int(min(ks, key=lambda kk: np.abs(raw - kk * w_p).min()))
    d = raw - k * w_p
    j = int(np.argmin(np.abs(d)))
    e_star, gap, kind = F.resonance(etas, d, GAP_MAX_GHZ)
    before = d[: max(int(np.searchsorted(etas, e_star)), 1)] if kind == "cross" else d
    cap = min(float(np.min(tr["captured"][i_key])), float(np.min(tr["captured"][f_key])))
    return dict(partner=f_key, k=k, Delta0_MHz=1e3 * d[0], Delta_pk_MHz=1e3 * d[-1],
                sweep_MHz=1e3 * (d[-1] - d[0]), min_abs_MHz=1e3 * abs(d[j]),
                eta_at_min=float(etas[j]), eta_star=e_star,
                gap_MHz=None if gap is None else 1e3 * gap, kind=kind,
                chirp_MHz=1e3 * float(np.abs(before).max()) / max(abs(k), 1),
                captured_min=cap, beat_MHz=(1e3 * d).round(3).tolist())


def verdict(b, t_g):
    swept = abs(b["sweep_MHz"]) >= SWEPT_MHZ
    bw_MHz = 1e3 * 4.0 / t_g                       # ~ the m = 3 envelope's spectral reach
    if b["kind"] == "cross":
        return "chirp"
    if not swept and abs(b["Delta0_MHz"]) < GAP_MHZ:
        return "resonant"
    if not swept and b["min_abs_MHz"] <= bw_MHz:
        return "drag"
    return "unclear"


def run(job):
    from snail_solver import floquet as F
    from snail_solver.device_utils import build_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    wp, eta, worst, levels = job
    t0 = time.time()
    dev, branch = L.device()
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels)
    t_g = float(nominal_t_g(cfg, eta))
    cpl, w_p, pk = build_coupler(cfg, t_g, 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    H = cpl.to_qutip_hamiltonian()
    lin = np.real(np.diag(sum(cpl.omega[m] * (cpl.ad_ops[m] @ cpl.a_ops[m])
                              for m in range(cpl.n_modes))))
    m = F.model_from_coupler(cpl, w_p)
    P = np.eye(m.H0.shape[0], dtype=complex)
    H_static = m.H0.copy()
    for n in range(1, max(m.g_n) + 1):
        P = P @ m.Xs
        H_static = H_static + m.g_n.get(n, 0.0) * P
    D = L.dressed_comp(cpl, H_static)
    col = list(INPUTS).index(worst)
    dest, leak = destination(cpl, H, D, lin, t_g, col, PARTNERS)
    i_occ = INPUTS[worst]
    f_occ = [tuple(int(c) for c in k) for k, _ in dest]
    etas = np.linspace(0.0, ETA_REACH * float(pk), N_ETA)
    tr = F.track(m, etas, n_steps=STEPS, diabatic_of=[i_occ] + f_occ)
    i_key = F.key(i_occ)
    procs = []
    for (f_key, share) in dest:
        b = beat_summary(tr, i_key, f_key, w_p)
        b["share"] = share
        b["verdict"] = verdict(b, t_g)
        procs.append(b)
    lead = procs[0]
    peak_verdict = ("diffuse" if lead["share"] < DIFFUSE or lead["captured_min"] < 0.5
                    else lead["verdict"])
    return {"w_p_GHz": wp, "eta": eta, "eta_peak": float(pk), "levels": levels,
            "t_g_ns": round(t_g, 4), "input": worst, "leak_input": leak,
            "verdict": peak_verdict, "processes": procs,
            "eta_grid": etas.round(5).tolist(), "steps": STEPS,
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("peaks")
    ap.add_argument("--levels", type=int, default=24)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.peaks)))
    jobs = [(round(float(r["w_p_GHz"]), 6), float(r["eta"]), r["worst_input"], a.levels)
            for r in rows]
    # slowest (lowest w_p: most steps of the dense ladder per period) first, then strided
    jobs.sort(key=lambda j: j[0])
    i, n = (int(x) for x in a.shard.split("/"))
    jobs = jobs[i::n]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"s{i}of{n}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(round(r["w_p_GHz"], 6), r["eta"]) for r in map(json.loads, open(path))}
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"shard {i}/{n}: {len(jobs)} peaks, {len(todo)} to run on {a.workers} workers",
          flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a") as f:
        futs = {ex.submit(run, j): j for j in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            j = futs[fu]
            try:
                r = fu.result()
            except Exception as e:                       # keep going; log and skip
                print(f"[{k}/{len(todo)}] w_p={j[0]:.3f} eta={j[1]} FAILED: {e!r}", flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            p = r["processes"][0]
            print(f"[{k}/{len(todo)}] w_p={r['w_p_GHz']:.3f} eta={r['eta']} {r['input']}->"
                  f"{p['partner']} ({p['share']:.0%}) k={p['k']} D0={p['Delta0_MHz']:+.1f} "
                  f"sweep={p['sweep_MHz']:+.1f} MHz {p['kind']} -> {r['verdict']} "
                  f"{r['seconds']:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    main()
