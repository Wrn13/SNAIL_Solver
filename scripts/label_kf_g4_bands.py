"""Identify the resonances behind the dark (leaky) bands of the g4 x w_p leakage map (2026-11-16).

The scan rows keep only the per-input leakage, not where the population went. Here, for
representative points inside each dark band, the same uncalibrated pulse is re-run on the GPU
(the leak_sweep_gpu.py engine and step plan, so the leakage matches the stored row) and the
final states are projected on the static dressed eigenstates. For each computational input
the strongest non-computational destination |A B C> (dressed label = its dominant bare Fock
state, A/B = qubits, C = coupler) is kept, with the pump-photon count
k = round((E_dest - E_src) / w_p) and the residual (E_dest - E_src - k w_p): the pulse's Stark
shift that brings the process onto resonance during the ramp.

Stage "run" (GPU) -> OUT/figs/band_labels.json ; stage "plot" -> OUT/figs/g4_leak_threshold_labeled.png

    label_kf_g4_bands.py run  [OUT] [--g4 2.0,3.0,...] [--min-width 0.008] [--wp-min 0.2]
    label_kf_g4_bands.py plot [OUT]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
DEFAULT_OUT = "results/g4_scan/kf_g4_scan_eta2_2026-11-10"
TWO_PI = 2 * np.pi
COMP = [(0, 0), (1, 0), (0, 1), (1, 1)]


def g4_dir(out, g4):
    return os.path.join(out, "g4_" + f"{g4:.2f}".replace(".", "p"))


def pick_points(data, g4s, wp_min, min_width, thresh=1e-2):
    """Per g4 row: each run of leak >= thresh at w_p >= wp_min at least min_width wide ->
    its centre point and its leakiest point."""
    pts = []
    for g4 in g4s:
        row = data[g4]
        w = np.array(sorted(x for x in row if x >= wp_min - 1e-9))
        L = np.array([row[x][0] for x in w])
        bad = L >= thresh
        k = 0
        while k < len(w):
            if not bad[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(w) and bad[j + 1] and w[j + 1] - w[j] < 0.0015:
                j += 1
            if w[j] - w[k] >= min_width - 1e-9:
                c = (k + j) // 2
                m = k + int(np.argmax(L[k:j + 1]))
                for i in sorted({c, m}):
                    pts.append({"g4": g4, "w_p": float(w[i]), "run": [float(w[k]), float(w[j])],
                                "leak_row": float(L[i]), "top_row": float(row[w[i]][1])})
            k = j + 1
    return pts


def labels_of(cpl, V):
    dims = list(cpl.dims)
    lab = []
    for j in range(V.shape[1]):
        i = int(np.argmax(np.abs(V[:, j]) ** 2))
        lab.append(tuple(int(x) for x in np.unravel_index(i, dims)))
    return lab


def run_points(pts, eta=2.0, levels=16, cr=0.3, batch=32):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import leak_sweep_gpu as G
    from snail_solver import jax_engine as J
    from snail_solver.floquet import model_from_coupler
    out = []
    by = {}
    for p in pts:
        by.setdefault(p["g4"], []).append(p)
    for g4, group in sorted(by.items()):
        dev = os.path.join(g4_dir(ARGS.out, g4), "device.json")
        for b0 in range(0, len(group), batch):
            chunk = group[b0:b0 + batch]
            t0 = time.time()
            preps = [G.prepare(dev, p["w_p"], eta, levels) for p in chunk]
            c0 = preps[0]["cpl"]
            eng = J.build_engine(c0)
            t_g = preps[0]["t_g"]
            omegas = np.stack([p["cpl"].frequency_vector() for p in preps])
            max_Omega = max(float(np.abs(eng.M @ om).max()) for om in omegas)
            n_seg = int(np.clip(np.ceil(t_g / 5.0), 1, 4000))
            sps = int(np.ceil(int(np.ceil(t_g * max_Omega / cr)) / n_seg))
            _, order, sq = eng.step_plan(t_g, eng.omega_vec0, None, cr, n_seg * sps)
            dims = list(c0.dims)
            occ_c = np.array([np.unravel_index(i, dims)[2] for i in range(int(np.prod(dims)))])
            top = (occ_c == dims[2] - 1).astype(float)
            f = G.make_runner(eng, t_g, n_seg, sps, order, sq, occ_c, top)
            pp = [J._to_jax(J.pulse_params(p["cpl"])) for p in preps]
            params = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *pp)
            Psi, tm, _ = f(jnp.asarray(omegas), params, jnp.asarray(np.stack([p["D"] for p in preps])))
            Psi, tm = np.asarray(Psi), np.asarray(tm)
            for k, (p, pr) in enumerate(zip(chunk, preps)):
                cpl = pr["cpl"]
                m = model_from_coupler(cpl, pr["wp"])
                P = np.eye(m.H0.shape[0], dtype=complex)
                H = m.H0.copy()
                for n in range(1, max(m.g_n) + 1):
                    P = P @ m.Xs
                    H = H + m.g_n.get(n, 0.0) * P
                E, V = np.linalg.eigh(H)
                lab = labels_of(cpl, V)
                psi_lab = np.exp(-1j * pr["lin"] * t_g)[:, None] * Psi[k]
                pops = np.abs(V.conj().T @ psi_lab) ** 2              # (eigen, input)
                comp_idx = [lab.index((a, b, 0)) for a, b in COMP]
                res = []
                for c, (a, b) in enumerate(COMP):
                    q = pops[:, c].copy()
                    q[comp_idx] = 0.0
                    order_ = np.argsort(q)[::-1][:3]
                    dests = []
                    for j in order_:
                        dE = (E[j] - E[comp_idx[c]]) / TWO_PI                  # GHz
                        kk = int(round(dE / pr["wp"]))
                        dests.append({"state": lab[j], "pop": float(q[j]), "k": kk,
                                      "resid_MHz": float((dE - kk * pr["wp"]) * 1e3)})
                    res.append({"input": [a, b], "leak": float(q.sum()), "dest": dests})
                out.append({**p, "leak_gpu": float(np.mean([r["leak"] for r in res])),
                            "top_gpu": float(tm[k]), "channels": res,
                            "E001_GHz": float((E[lab.index((0, 0, 1))] - E[comp_idx[0]]) / TWO_PI)})
            print(f"g4 {g4:.2f}: {len(chunk)} pts in {time.time() - t0:.0f} s", flush=True)
    return out


def main_run():
    import plot_kf_g4_valid as P
    data = P.load(ARGS.out)
    g4s = [float(x) for x in ARGS.g4.split(",")]
    pts = pick_points(data, g4s, ARGS.wp_min, ARGS.min_width)
    print(f"{len(pts)} points", flush=True)
    res = run_points(pts)
    os.makedirs(os.path.join(ARGS.out, "figs"), exist_ok=True)
    json.dump(res, open(os.path.join(ARGS.out, "figs", "band_labels.json"), "w"), indent=1)


def fmt(s):
    return f"|{s[0]}{s[1]}{s[2]}⟩"


def main_summary():
    res = json.load(open(os.path.join(ARGS.out, "figs", "band_labels.json")))
    for r in res:
        main = max(r["channels"], key=lambda c: c["leak"])
        d = main["dest"][0]
        print(f"g4 {r['g4']:.2f} wp {r['w_p']:.3f} run {r['run'][0]:.3f}-{r['run'][1]:.3f} "
              f"L {r['leak_row']:.2e}/{r['leak_gpu']:.2e} top {r['top_gpu']:.0e}  "
              f"in |{main['input'][0]}{main['input'][1]}0> -> {fmt(d['state'])} p={d['pop']:.2f} "
              f"k={d['k']} res {d['resid_MHz']:+.0f} MHz"
              + "".join(f" | {fmt(x['state'])} {x['pop']:.2f} k{x['k']}" for x in main["dest"][1:2]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary"])
    ap.add_argument("out", nargs="?", default=DEFAULT_OUT)
    ap.add_argument("--g4", default="2.0,2.5,3.0,3.54,4.0,4.5,5.0,5.5,6.0")
    ap.add_argument("--wp-min", type=float, default=0.2)
    ap.add_argument("--min-width", type=float, default=0.008)
    ARGS = ap.parse_args()
    {"run": main_run, "summary": main_summary}[ARGS.stage]()
