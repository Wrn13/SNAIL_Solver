"""Independently calibrated BARE (un-chirped, no DRAG) gate for every pass A column of a
calibrated drag-curve run -- the fair baseline for the chirp.

Pass A's `flat` entry is an ABLATION: the chirped pulse's operating point (carrier offset
`wp_offset`, length `t_g`) played with the chirp zeroed. Both were fitted WITH the chirp
tracking the Stark shift, so they are not the bare pulse's own optimum. Here the bare pulse
gets its own: at the column's pump w_p and the same fixed peak |eta| (amp_scale re-derived
from t_g by fixed_eta_amp_scale, as in every calibration), maximise the swap probability
P(|01> -> |10>) -- the metric pass A calibrates the chirped gate on -- over (wp_offset, t_g):

  0. check: P at pass A's (wp_offset, t_g) with no chirp must reproduce the stored
     flat.transfer (same device / envelope / levels) -- else the column is refused;
  1. coarse carrier-offset scan at pass A's t_g, +-S about pass A's offset, 2 MHz steps,
     S = max(20 MHz, 1.3 x the chirp's excursion) -- a static carrier can sit anywhere
     inside the range the chirp sweeps; widened by 10 MHz (up to 3x) while the maximum
     sits on an edge;
  2. length scan at the best offset (tune_up.length_rabi: 0.7-1.3 t_g0, extended until
     the maximum is interior, refined);
  3. joint Nelder-Mead polish of (offset, t_g), <= 30 evaluations;
  4. score the gate there exactly as pass A scores (score_gate: F_avg with virtual Z,
     leakage, transfer).

Inputs are frozen into OUT/jobs.json by `prepare` (home box), so every shard reads the same
list; a shard takes jobs[i::N] FIRST and only then skips finished columns (shard-before-skip).

  calibrate_bare.py prepare RUN_DIR OUT [--parts hi,lo,peaks_hi,peaks_lo]
  calibrate_bare.py run OUT --shard I/N [--workers 70] [--levels 16] [--device DEV]

Output: OUT/columns/col_<w_p>.json, one per column.
"""
import argparse
import glob
import json
import logging
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

STEP_MHZ = 2.0
SPAN_MIN_MHZ = 20.0
POLISH_FEV = 30
EDGE_ROUNDS = 3        # widen the offset scan while its maximum sits on an edge
CHECK_TOL = 2e-3          # |P(replayed) - flat.transfer| allowed
SOLVER = {"atol": 1e-10, "rtol": 1e-8, "nsteps": 500000}


def prepare(run_dir, out, parts):
    jobs = {}
    for part in parts:
        for f in sorted(glob.glob(os.path.join(run_dir, part, "passA_fine", "columns",
                                               "col_*.json"))):
            d = json.load(open(f))
            if not d.get("ok") or not d.get("flat"):
                continue
            w = round(float(d["w_p_GHz"]), 4)
            if w in jobs:
                continue
            jobs[w] = {"w_p_GHz": float(d["w_p_GHz"]), "delta_GHz": d["delta_GHz"],
                       "source": os.path.relpath(f), "target_eta": d["target_eta"],
                       "branch": d["branch"], "coupler_levels": d["coupler_levels"],
                       "envelope_m": d["envelope_m"],
                       "rec": d["operating_point"], "flat": d["flat"],
                       "chirped": d["fidelity"]}
    jobs = [jobs[w] for w in sorted(jobs)]
    os.makedirs(os.path.join(out, "columns"), exist_ok=True)
    if os.path.exists(os.path.join(out, "jobs.json")):
        sys.exit(f"{out}/jobs.json exists -- not overwriting")
    json.dump({"run_dir": run_dir, "parts": parts, "created": time.strftime("%F %T"),
               "jobs": jobs}, open(os.path.join(out, "jobs.json"), "w"), indent=1)
    print(f"{len(jobs)} columns -> {out}/jobs.json")


def col_tag(w):
    return f"col_{w:.4f}".replace(".", "p")


def chirp_excursion_MHz(coeffs, t_g):
    from snail_solver.envelope import make_chirp
    ch = make_chirp(coeffs, t_g)
    if ch is None:
        return 0.0
    t = np.linspace(0.0, t_g, 401)
    d = np.asarray(ch.detuning(t), dtype=float)
    return float((d.max() - d.min()) * 1e3)


def calibrate(job, device, out):
    from snail_solver.device_utils import load_device, transfer_probability
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.subharmonic_gate_scan import scan_config
    from snail_solver.tune_up import fixed_eta_amp_scale, length_rabi, nominal_t_g
    from snail_solver.tune_up_sweep import score_gate
    from scipy.optimize import minimize

    t0 = time.time()
    path = os.path.join(out, "columns", col_tag(job["w_p_GHz"]) + ".json")
    log = logging.getLogger(path)
    log.handlers[:] = [logging.FileHandler(path[:-5] + ".log", mode="w")]
    log.setLevel(logging.INFO)
    log.handlers[0].setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    eta = float(job["target_eta"])
    rec0 = job["rec"]
    base = scan_config(load_device(device), max_drag_channels=0,
                       envelope_m=int(job["envelope_m"]))
    cfg = config_at_wp(base, job["w_p_GHz"], branch=job["branch"],
                       levels=int(job["coupler_levels"]), chirp_coeffs_GHz=[])
    nfev = [0]

    def P(wp, t_g):
        nfev[0] += 1
        return float(transfer_probability(cfg, float(t_g),
                                          fixed_eta_amp_scale(cfg, float(t_g), eta),
                                          float(wp), SOLVER, chirp_coeffs_GHz=[]))

    row = {"w_p_GHz": job["w_p_GHz"], "delta_GHz": job["delta_GHz"],
           "source": job["source"], "target_eta": eta,
           "coupler_levels": job["coupler_levels"], "ok": False}
    try:
        # 0. reproduce pass A's flat ablation
        wp0, tg0 = float(rec0["wp_offset_GHz"]), float(rec0["t_g_ns"])
        p_chk = P(wp0, tg0)
        row["check"] = {"replayed": p_chk, "stored": job["flat"]["transfer"]}
        log.info(f"check: P={p_chk:.6f} vs stored flat {job['flat']['transfer']:.6f}")
        if abs(p_chk - job["flat"]["transfer"]) > CHECK_TOL:
            raise RuntimeError(f"replay mismatch {p_chk:.6f} vs "
                               f"{job['flat']['transfer']:.6f}")
        # 1. coarse offset scan
        exc = chirp_excursion_MHz(rec0.get("chirp_coeffs_GHz") or [], tg0)
        S = max(SPAN_MIN_MHZ, 1.3 * exc)
        offs = wp0 + 1e-3 * np.arange(-S, S + 1e-9, STEP_MHZ)
        Ps = np.array([P(o, tg0) for o in offs])
        k = int(np.argmax(Ps))
        for _ in range(EDGE_ROUNDS):
            if 0 < k < offs.size - 1:
                break
            new = (offs[-1] + 1e-3 * STEP_MHZ * np.arange(1, 6) if k == offs.size - 1
                   else offs[0] - 1e-3 * STEP_MHZ * np.arange(5, 0, -1))
            Pn = np.array([P(o, tg0) for o in new])
            offs, Ps = ((np.concatenate([offs, new]), np.concatenate([Ps, Pn]))
                        if k == offs.size - 1 else
                        (np.concatenate([new, offs]), np.concatenate([Pn, Ps])))
            k = int(np.argmax(Ps))
            log.info(f"offset scan: maximum on an edge, widened to "
                     f"[{(offs[0] - wp0) * 1e3:+.0f}, {(offs[-1] - wp0) * 1e3:+.0f}] MHz")
        row["offset_scan"] = {"t_g_ns": tg0, "offsets_GHz": offs.tolist(), "P": Ps.tolist(),
                              "chirp_excursion_MHz": exc, "span_MHz": S}
        log.info(f"offset scan +-{S:.1f} MHz (chirp excursion {exc:.1f}): best "
                 f"{(offs[k] - wp0) * 1e3:+.1f} MHz P={Ps[k]:.5f}")
        # 2. length at that offset
        t_nom = nominal_t_g(cfg, eta)
        L = length_rabi(cfg, eta, t_nom * np.linspace(0.7, 1.3, 9), wp_offset_GHz=offs[k],
                        chirp_coeffs_GHz=[], solver=SOLVER, logger=log)
        tg1 = float(L["t_g_ns"])
        # 3. joint polish (MHz, ns units so the simplex is balanced)
        res = minimize(lambda x: -P(wp0 + 1e-3 * x[0], x[1]),
                       x0=[(offs[k] - wp0) * 1e3, tg1], method="Nelder-Mead",
                       options={"initial_simplex": [[(offs[k] - wp0) * 1e3, tg1],
                                                    [(offs[k] - wp0) * 1e3 + 1.0, tg1],
                                                    [(offs[k] - wp0) * 1e3, tg1 + 2.0]],
                                "xatol": 0.05, "fatol": 1e-6, "maxfev": POLISH_FEV})
        wp_b, tg_b = wp0 + 1e-3 * float(res.x[0]), float(res.x[1])
        log.info(f"polish: offset {(wp_b - wp0) * 1e3:+.2f} MHz, t_g {tg_b:.2f} ns, "
                 f"P={-res.fun:.6f} ({res.nfev} evals)")
        # 4. score exactly as pass A does
        rec = dict(rec0, wp_offset_GHz=wp_b, t_g_ns=tg_b, chirp_coeffs_GHz=[],
                   amp_scale=fixed_eta_amp_scale(cfg, tg_b, eta))
        sc = score_gate(cfg, rec, [], solver=SOLVER, drag_channels=None)
        row.update({"ok": True,
                    "operating_point": {"wp_offset_GHz": wp_b, "t_g_ns": tg_b,
                                        "amp_scale": rec["amp_scale"],
                                        "t_g_over_t_g0": tg_b / t_nom,
                                        "length_railed": bool(L.get("railed"))},
                    "fidelity": {k2: sc[k2] for k2 in ("F_avg", "leakage", "transfer",
                                                       "t_g_ns", "peak_eta")},
                    "infidelity_coherent": 1.0 - sc["F_avg"],
                    "ablation_flat": job["flat"], "chirped": job["chirped"]})
        log.info(f"bare calibrated: 1-F={1 - sc['F_avg']:.4e} leak={sc['leakage']:.2e} "
                 f"T={sc['transfer']:.5f}  (ablation 1-F={1 - job['flat']['F_avg']:.4e}, "
                 f"chirped 1-F={1 - job['chirped']['F_avg']:.4e})")
    except Exception as exc:                       # noqa: BLE001 - recorded
        row["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("failed")
    row["nfev"] = nfev[0]
    row["seconds"] = time.time() - t0
    with open(path + ".tmp", "w") as fh:
        json.dump(row, fh, indent=1)
    os.replace(path + ".tmp", path)
    return job["w_p_GHz"], row["ok"], row["seconds"]


def _worker(a):
    return calibrate(*a)


def run(out, shard, nshards, workers, device):
    from multiprocessing import get_context
    jobs = json.load(open(os.path.join(out, "jobs.json")))["jobs"]
    mine = jobs[shard::nshards]                     # shard FIRST, then skip
    todo = [j for j in mine if not os.path.exists(
        os.path.join(out, "columns", col_tag(j["w_p_GHz"]) + ".json"))]
    print(f"[{time.strftime('%T')}] shard {shard}/{nshards}: {len(mine)} columns, "
          f"{len(todo)} to do, {workers} workers", flush=True)
    with get_context("spawn").Pool(min(workers, max(len(todo), 1))) as pool:
        for w, ok, s in pool.imap_unordered(_worker, [(j, device, out) for j in todo]):
            print(f"[{time.strftime('%T')}] w_p={w:.4f} {'ok' if ok else 'FAILED'} "
                  f"{s / 60:.1f} min", flush=True)
    print(f"[{time.strftime('%T')}] shard {shard}/{nshards} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("run_dir"); p.add_argument("out")
    p.add_argument("--parts", default="hi,lo,peaks_hi,peaks_lo")
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--shard", default="0/1")
    r.add_argument("--workers", type=int, default=70)
    r.add_argument("--device", default="devices/6Gate4.7SNAIL_kerrfree.json")
    r.add_argument("--only", type=float, default=None, help="one w_p (GHz), for testing")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.run_dir, a.out, a.parts.split(","))
    else:
        i, n = (int(x) for x in a.shard.split("/"))
        if a.only is not None:
            jobs = json.load(open(os.path.join(a.out, "jobs.json")))["jobs"]
            j = min(jobs, key=lambda j: abs(j["w_p_GHz"] - a.only))
            print(calibrate(j, a.device, a.out))
        else:
            run(a.out, i, n, a.workers, a.device)


if __name__ == "__main__":
    main()
