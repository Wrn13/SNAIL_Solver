"""Re-score each column's BARE pulse at its own resonance: the measured ridge at eta*.

    rescore_bare_at_ridge.py SCAN.h5[,SCAN2.h5...] COLUMNS_DIR OUT.json [WORKERS]

`curve_drag_vs_bare.py` scores "bare" (no chirp, no DRAG, own length refitted) at the
CHIRPED gate's carrier ``wp_offset = delta0 + c0 + residual``, where c0 is the uniform
time average of the chirp (0.41 Delta_S(eta*) on sine_power m = 3). A flat-carrier
shaped pulse is resonant at its own chevron centre, ``delta0 + M2 Delta_S(eta*)``
(M2 = 0.83, the Rabi-weighted average): the measured ridge at eta*. This pass scores
the bare pulse there, so chirp-vs-bare compares the chirp against the BEST constant
carrier rather than a mistuned one.

The ridge carrier is recomputed from each column's stored Rabi table with the current
`ridge_chirp.law_from_table` (same contrast_min as the scan): delta0 + M2 * shift(eta*).
The raw top-rung chevron centre is recorded beside it. Nothing in the stored scan is
modified; rows merge across files as in curve_drag_vs_bare (a later solved row wins).
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

SRC_LIST = sys.argv[1].split(",")
COLDIRS = sys.argv[2].split(",")
OUT = sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 12


def _key(r):
    return f"{r['delta_GHz']:+.4f}|{r['target_eta']:.2f}"


def _rabi_path(delta_GHz, eta):
    """The stored col_<tag>_rabi.npz for this column (first COLUMNS_DIR that has it)."""
    import numpy as np
    for d in COLDIRS:
        for f in glob.glob(os.path.join(d, "col_*_rabi.npz")):
            tag = os.path.basename(f)[4:-len("_rabi.npz")]
            dpart, epart = tag.split("_eta")
            s = -1.0 if dpart[1] == "m" else 1.0
            dv = s * float(dpart[2 if s < 0 else 1:].replace("p", "."))
            ev = float(epart.replace("p", "."))
            if abs(dv - delta_GHz) < 1e-6 and abs(ev - eta) < 1e-6:
                return f
    return None


def _one(job):
    try:
        return _one_inner(job)
    except Exception as exc:                       # one bad column is not fatal
        return {"key": job["key"], "delta_GHz": job["row"]["delta_GHz"],
                "target_eta": job["row"]["target_eta"], "F_avg": None,
                "error": f"{type(exc).__name__}: {exc}", "seconds": 0.0,
                "carrier_ridge_MHz": float("nan"), "stored_wp_offset_MHz": float("nan"),
                "t_g_ns": float("nan")}


def _one_inner(job):
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    from snail_solver.ridge_chirp import law_from_table, shift_MHz
    from snail_solver.ridge_refit import load_npz_rabi
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up_sweep import score_gate

    r, base = job["row"], job["device"]
    eta = float(r["target_eta"])
    cfg = config_at_wp(base, r["w_p_GHz"], branch=r["branch"],
                       levels=int(r["coupler_levels"]), chirp_coeffs_GHz=[])
    table = load_npz_rabi(job["rabi"])
    law = law_from_table(table, cfg, eta, contrast_min=job["contrast_min"])
    carrier_MHz = float(law["delta0"]) + float(law["M2"]) * float(shift_MHz(law, eta))
    chev = table["chevrons"]
    top = max(chev, key=lambda c: float(c["eta"]))
    top_centre_MHz = 1e3 * float((top.get("fit") or {}).get("center_GHz", np.nan))
    rec = dict(r["operating_point"])
    stored_wp_MHz = 1e3 * float(rec["wp_offset_GHz"])
    rec["wp_offset_GHz"] = carrier_MHz * 1e-3
    t0 = time.perf_counter()
    s = score_gate(cfg, rec, [], drag_channels=None, refit_length=True,
                   tg_points=job["tg_points"], tg_lo=job["tg_lo"], tg_hi=job["tg_hi"])
    return {"key": job["key"], "delta_GHz": r["delta_GHz"], "target_eta": eta,
            "seconds": time.perf_counter() - t0,
            "carrier_ridge_MHz": carrier_MHz, "top_rung_centre_MHz": top_centre_MHz,
            "stored_wp_offset_MHz": stored_wp_MHz, "delta0_MHz": float(law["delta0"]),
            "M2": float(law["M2"]), "railed": bool(law["railed"]),
            "F_avg": s["F_avg"], "leakage": s["leakage"], "transfer": s["transfer"],
            "t_g_ns": s["t_g_ns"], "amp_scale": s["amp_scale"]}


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    from snail_solver.h5_io import load_doc

    done = {}
    if os.path.exists(OUT):
        done = {r["key"]: r for r in json.load(open(OUT)) if r.get("F_avg") is not None}
    rows, dev, settings = {}, None, {}
    for src in SRC_LIST:
        d = load_doc(src)
        scan = d.get("scan") or d
        dev, settings = scan["device"], scan.get("settings") or {}
        for r in scan["rows"]:
            k = _key(r)
            if k in rows and rows[k].get("ok") and not r.get("ok"):
                continue
            rows[k] = r
    jobs, missing = [], []
    for k, r in rows.items():
        if not r.get("ok") or k in done:
            continue
        p = _rabi_path(float(r["delta_GHz"]), float(r["target_eta"]))
        if p is None:
            missing.append(k)
            continue
        jobs.append({"key": k, "row": r, "device": dev, "rabi": p,
                     "contrast_min": float(settings.get("contrast_min", 0.35)),
                     "tg_points": int(settings.get("tg_points", 9) or 9),
                     "tg_lo": float(settings.get("tg_lo", 0.7) or 0.7),
                     "tg_hi": float(settings.get("tg_hi", 1.3) or 1.3)})
    print(f"{len(rows)} columns; {len(jobs)} to score on {WORKERS} workers; "
          f"{len(done)} reused; no Rabi table for {missing}", flush=True)
    res = dict(done)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, out in enumerate(ex.map(_one, jobs), 1):
            res[out["key"]] = out
            print(f"  [{i}/{len(jobs)}] {out['key']} carrier {out['carrier_ridge_MHz']:+.3f} "
                  f"(stored {out['stored_wp_offset_MHz']:+.3f}) 1-F={1 - out['F_avg']:.4e} "
                  f"t_g={out['t_g_ns']:.1f} ({out['seconds']:.0f}s)" if out.get("F_avg") is not None
                  else f"  [{i}/{len(jobs)}] {out['key']} FAILED {out['error']}", flush=True)
            json.dump(sorted(res.values(), key=lambda r: r["delta_GHz"]),
                      open(OUT, "w"), indent=1)
    print(f"wrote {OUT} ({len(res)} rows)", flush=True)
