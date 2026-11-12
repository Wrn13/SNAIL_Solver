"""Early-stop gate for a calibration run: is the calibration good enough to continue?

Reads every finished column (DIR/columns/col_*.json, as subharmonic_gate_scan caches them)
and judges the calibrated COHERENT infidelity (infidelity_coherent: the gate error without
T1/T2), outside the w_p ~ w_s/n coupler-heating band (default 1.55-1.63 GHz, known bad).

PASS needs all of
    ok fraction         >= --min-ok        (default 0.5)
    best infidelity     <= --best-max      (default 1e-2)
    columns <= --good   >= --min-good      (default 5 columns at <= 1e-2)

Reference (|eta| = 1.3, pass A, bare + chirp): g4 = 0 run best 3.2e-3, 10th percentile
7e-3; Kerr-free 12-level run (first 48 columns, 1.50-1.55 GHz) median 3.6e-3.

Also audits that every column was calibrated off its MEASURED Rabi ridge
(operating_point.chirp_source == "ridge"): columns on the k2/k4 law are a STOP; ridge
columns that fell back chirp-free (railed / no usable ridge / no measurable shift) are
counted by reason.

Writes DIR/../gate_<passdir>.json and prints the verdict. Exit 0 = PASS, 2 = STOP,
3 = nothing finished yet.

Usage:  calib_gate_check.py PASS_DIR [--best-max 1e-2] [--good 1e-2] [--min-good 5]
                            [--min-ok 0.5] [--exclude 1.55:1.63]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pass_dir")
    ap.add_argument("--best-max", type=float, default=1e-2)
    ap.add_argument("--good", type=float, default=1e-2)
    ap.add_argument("--min-good", type=int, default=5)
    ap.add_argument("--min-ok", type=float, default=0.5)
    ap.add_argument("--exclude", default="1.55:1.63")
    a = ap.parse_args()
    lo, hi = (float(x) for x in a.exclude.split(":"))
    cols = []
    for f in sorted(glob.glob(os.path.join(a.pass_dir, "columns", "col_*.json"))):
        d = json.load(open(f))
        if lo <= d["w_p_GHz"] <= hi:
            continue
        cols.append(d)
    if not cols:
        print(f"no finished columns in {a.pass_dir}")
        sys.exit(3)
    ok = [d for d in cols if d.get("ok") and d.get("infidelity_coherent") is not None]
    ic = np.array([d["infidelity_coherent"] for d in ok]) if ok else np.array([np.inf])
    it = np.array([d["infidelity_total"] for d in ok]) if ok else np.array([np.inf])
    frac_ok = len(ok) / len(cols)
    n_good = int(np.sum(ic <= a.good))
    best = float(ic.min())
    checks = {
        f"ok fraction {frac_ok:.0%} >= {a.min_ok:.0%}": frac_ok >= a.min_ok,
        f"best coherent infidelity {best:.1e} <= {a.best_max:.0e}": best <= a.best_max,
        f"{n_good} columns <= {a.good:.0e} (need {a.min_good})": n_good >= a.min_good,
    }
    src = {}
    for d in cols:
        op = d.get("operating_point") or {}
        k = op.get("chirp_source", "law")
        if k == "ridge" and op.get("chirp_free"):
            k = f"ridge, chirp-free ({op.get('chirp_free_reason')})"
        src[k] = src.get(k, 0) + 1
    n_law = sum(v for k, v in src.items() if not k.startswith("ridge"))
    checks[f"all columns from the measured ridge ({n_law} on the k2/k4 law)"] = n_law == 0
    verdict = "PASS" if all(checks.values()) else "STOP"
    order = np.argsort(ic)[:8]
    best_cols = [dict(w_p_GHz=ok[i]["w_p_GHz"], infidelity_coherent=float(ic[i]),
                      infidelity_total=float(it[i]),
                      t_g_ns=ok[i]["operating_point"].get("t_g_ns"),
                      amp_scale=ok[i]["operating_point"].get("amp_scale"))
                 for i in order] if ok else []
    rep = dict(pass_dir=a.pass_dir, verdict=verdict, n_columns=len(cols), n_ok=len(ok),
               excluded_GHz=[lo, hi], chirp_sources=src, checks={k: bool(v) for k, v in checks.items()},
               median_coherent=float(np.median(ic)), best=best_cols)
    tag = os.path.basename(os.path.normpath(a.pass_dir))
    path = os.path.join(os.path.dirname(os.path.normpath(a.pass_dir)), f"gate_{tag}.json")
    json.dump(rep, open(path, "w"), indent=1)
    print(f"{verdict}: {a.pass_dir} ({len(cols)} columns, {len(ok)} ok, median coherent "
          f"infidelity {np.median(ic):.1e})")
    for k, v in checks.items():
        print(f"  [{'x' if v else ' '}] {k}")
    print("  chirp source: " + ", ".join(f"{k}: {v}" for k, v in sorted(src.items())))
    for b in best_cols:
        print(f"  w_p={b['w_p_GHz']:.3f}  coherent {b['infidelity_coherent']:.1e}  "
              f"total {b['infidelity_total']:.1e}  t_g={b['t_g_ns']:.1f} ns  "
              f"amp_scale={b['amp_scale']}")
    print(f"-> {path}")
    sys.exit(0 if verdict == "PASS" else 2)


if __name__ == "__main__":
    main()
