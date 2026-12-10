"""Ridge chirp with a fitted SCALE: the pass A ridge chirp, its drive-dependent part
multiplied by s, with (carrier offset, length, s) refined JOINTLY -- the same joint polish
the bare baseline got (scripts/calibrate_bare.py), so bare vs chirp is a fair comparison.

The chirp's SHAPE is still the measured ridge's (pass A's chirp_coeffs_GHz, whose constant
term is 0 in every column: the static part lives in wp_offset); only its size is fitted.
s = 0 is the bare pulse and the seeds include the calibrated bare optimum, so the result
can never be worse (on the transfer objective) than the bare gate. s itself tests the ridge
model: s ~ 1 means the ridge chirp was right and only the sequential offset/length fit was
short; s << 1 means the instantaneous-resonance picture over-tracks.

Per column (chirp-free pass A columns -- no usable ridge, no chirp -- are skipped):
  0. check: P at pass A's operating point with s = 1 must reproduce pass A's chirped
     transfer (else refused);
  1. seeds on the line from the calibrated bare optimum (s = 0) to pass A's chirped one
     (s = 1): s = 0, 0.25, 0.5, 0.75, 1, offset and t_g interpolated; s = 0 and 1 reuse the
     stored transfers (no solve);
  2. +-6 MHz offset scan (2 MHz) at the best seed, to step off a local ridge;
  3. joint Nelder-Mead on (offset MHz, t_g ns, s), <= 40 evaluations, s clipped to [0, 1.5];
  4. score exactly as pass A does (score_gate: F_avg with virtual Z, leakage, transfer).
Objective: swap probability P(|01> -> |10>) at fixed peak |eta|, as in pass A and bare_calib.

  calibrate_chirp_scale.py prepare RUN_DIR OUT      (needs RUN_DIR/bare_calib finished)
  calibrate_chirp_scale.py run OUT --shard I/N [--workers 71]
Output: OUT/columns/col_<w_p>.json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_bare import SOLVER, col_tag  # noqa: E402

SEEDS = (0.0, 0.25, 0.5, 0.75, 1.0)
SCAN_MHZ, SCAN_STEP = 6.0, 2.0
POLISH_FEV = 40
S_MAX = 1.5
CHECK_TOL = 2e-3


def prepare(run_dir, out):
    bdir = os.path.join(run_dir, "bare_calib")
    jobs = json.load(open(os.path.join(bdir, "jobs.json")))["jobs"]
    keep, skipped = [], []
    for j in jobs:
        coeffs = j["rec"].get("chirp_coeffs_GHz") or []
        if not any(abs(c) > 0 for c in coeffs):
            skipped.append(j["w_p_GHz"])
            continue
        b = json.load(open(os.path.join(bdir, "columns", col_tag(j["w_p_GHz"]) + ".json")))
        if not b.get("ok"):
            skipped.append(j["w_p_GHz"])
            continue
        keep.append(dict(j, bare={"wp_offset_GHz": b["operating_point"]["wp_offset_GHz"],
                                  "t_g_ns": b["operating_point"]["t_g_ns"],
                                  "transfer": b["fidelity"]["transfer"],
                                  "F_avg": b["fidelity"]["F_avg"],
                                  "leakage": b["fidelity"]["leakage"]}))
    if os.path.exists(os.path.join(out, "jobs.json")):
        sys.exit(f"{out}/jobs.json exists -- not overwriting")
    os.makedirs(os.path.join(out, "columns"), exist_ok=True)
    json.dump({"run_dir": run_dir, "created": time.strftime("%F %T"),
               "skipped_chirp_free": skipped, "jobs": keep},
              open(os.path.join(out, "jobs.json"), "w"), indent=1)
    print(f"{len(keep)} columns, {len(skipped)} chirp-free skipped -> {out}/jobs.json")


def calibrate(job, device, out):
    from snail_solver.device_utils import load_device, transfer_probability
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.subharmonic_gate_scan import scan_config
    from snail_solver.tune_up import fixed_eta_amp_scale, nominal_t_g
    from snail_solver.tune_up_sweep import score_gate
    from scipy.optimize import minimize

    t0 = time.time()
    path = os.path.join(out, "columns", col_tag(job["w_p_GHz"]) + ".json")
    log = logging.getLogger(path)
    log.handlers[:] = [logging.FileHandler(path[:-5] + ".log", mode="w")]
    log.setLevel(logging.INFO)
    log.handlers[0].setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    eta = float(job["target_eta"])
    rec0, bare = job["rec"], job["bare"]
    C = np.asarray(rec0["chirp_coeffs_GHz"], dtype=float)
    base = scan_config(load_device(device), max_drag_channels=0,
                       envelope_m=int(job["envelope_m"]))
    cfg = config_at_wp(base, job["w_p_GHz"], branch=job["branch"],
                       levels=int(job["coupler_levels"]), chirp_coeffs_GHz=[])
    nfev = [0]

    def chirp(s):
        return [float(c) for c in s * C] if s > 0 else []

    def P(wp, t_g, s):
        nfev[0] += 1
        return float(transfer_probability(cfg, float(t_g),
                                          fixed_eta_amp_scale(cfg, float(t_g), eta),
                                          float(wp), SOLVER, chirp_coeffs_GHz=chirp(s)))

    row = {"w_p_GHz": job["w_p_GHz"], "delta_GHz": job["delta_GHz"], "target_eta": eta,
           "coupler_levels": job["coupler_levels"], "ok": False}
    try:
        wp1, tg1 = float(rec0["wp_offset_GHz"]), float(rec0["t_g_ns"])
        wpb, tgb = float(bare["wp_offset_GHz"]), float(bare["t_g_ns"])
        p_chk = P(wp1, tg1, 1.0)
        row["check"] = {"replayed": p_chk, "stored": job["chirped"]["transfer"]}
        log.info(f"check: P={p_chk:.6f} vs stored chirped {job['chirped']['transfer']:.6f}")
        if abs(p_chk - job["chirped"]["transfer"]) > CHECK_TOL:
            raise RuntimeError(f"replay mismatch {p_chk:.6f} vs "
                               f"{job['chirped']['transfer']:.6f}")
        # 1. seeds along bare -> chirped
        seeds = []
        for s in SEEDS:
            wp, tg = wpb + s * (wp1 - wpb), tgb + s * (tg1 - tgb)
            p = (bare["transfer"] if s == 0 else p_chk if s == 1 else P(wp, tg, s))
            seeds.append((p, wp, tg, s))
            log.info(f"seed s={s:.2f}: offset {(wp - wp1) * 1e3:+.2f} MHz, t_g {tg:.2f} ns, "
                     f"P={p:.6f}")
        p, wp, tg, s = max(seeds)
        # 2. local offset scan at the best seed
        offs = wp + 1e-3 * np.arange(-SCAN_MHZ, SCAN_MHZ + 1e-9, SCAN_STEP)
        Ps = [p if abs(o - wp) < 1e-12 else P(o, tg, s) for o in offs]
        k = int(np.argmax(Ps))
        if Ps[k] > p:
            p, wp = Ps[k], float(offs[k])
        log.info(f"offset scan at s={s:.2f}: best {(wp - wp1) * 1e3:+.2f} MHz P={p:.6f}")
        # 3. joint polish (MHz, ns, s)
        x0 = np.array([(wp - wp1) * 1e3, tg, s])
        simplex = [x0, x0 + [1.0, 0, 0], x0 + [0, 2.0, 0],
                   x0 + [0, 0, 0.15 if s < 1.3 else -0.15]]
        best = {"p": p, "x": x0.copy()}

        def f(x):
            sx = float(np.clip(x[2], 0.0, S_MAX))
            v = P(wp1 + 1e-3 * x[0], x[1], sx)
            if v > best["p"]:
                best.update(p=v, x=np.array([x[0], x[1], sx]))
            return -v
        res = minimize(f, x0, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "xatol": 0.02,
                                "fatol": 1e-6, "maxfev": POLISH_FEV})
        x = best["x"]
        wp_f, tg_f, s_f = wp1 + 1e-3 * float(x[0]), float(x[1]), float(x[2])
        log.info(f"polish: s={s_f:.3f}, offset {(wp_f - wp1) * 1e3:+.2f} MHz vs pass A, "
                 f"t_g {tg_f:.2f} ns, P={best['p']:.6f} ({res.nfev} evals)")
        # 4. score
        amp = fixed_eta_amp_scale(cfg, tg_f, eta)
        rec = dict(rec0, wp_offset_GHz=wp_f, t_g_ns=tg_f, amp_scale=amp,
                   chirp_coeffs_GHz=chirp(s_f))
        sc = score_gate(cfg, rec, chirp(s_f), solver=SOLVER, drag_channels=None)
        row.update({"ok": True, "scale": s_f,
                    "operating_point": {"wp_offset_GHz": wp_f, "t_g_ns": tg_f,
                                        "amp_scale": amp, "chirp_scale": s_f,
                                        "chirp_coeffs_GHz": chirp(s_f),
                                        "t_g_over_t_g0": tg_f / nominal_t_g(cfg, eta)},
                    "seeds": [{"s": q[3], "P": q[0]} for q in seeds],
                    "fidelity": {k2: sc[k2] for k2 in ("F_avg", "leakage", "transfer",
                                                       "t_g_ns", "peak_eta")},
                    "infidelity_coherent": 1.0 - sc["F_avg"],
                    "chirped_passA": job["chirped"], "bare": bare})
        log.info(f"scaled chirp: 1-F={1 - sc['F_avg']:.4e} leak={sc['leakage']:.2e} "
                 f"T={sc['transfer']:.5f}  (pass A chirp 1-F={1 - job['chirped']['F_avg']:.4e}, "
                 f"bare 1-F={1 - bare['F_avg']:.4e})")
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
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--shard", default="0/1")
    r.add_argument("--workers", type=int, default=71)
    r.add_argument("--device", default="devices/6Gate4.7SNAIL_kerrfree.json")
    r.add_argument("--only", type=float, default=None, help="one w_p (GHz), for testing")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.run_dir, a.out)
    elif a.only is not None:
        jobs = json.load(open(os.path.join(a.out, "jobs.json")))["jobs"]
        print(calibrate(min(jobs, key=lambda j: abs(j["w_p_GHz"] - a.only)), a.device, a.out))
    else:
        i, n = (int(x) for x in a.shard.split("/"))
        run(a.out, i, n, a.workers, a.device)


if __name__ == "__main__":
    main()
