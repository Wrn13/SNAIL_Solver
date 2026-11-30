"""Compare validate_ridge_only.sh's columns with the stored calibration they replay.

    compare_validation.py OUT SRC     # prints a markdown table
"""
import glob
import json
import os
import sys

import numpy as np


def cols(d):
    out = {}
    for f in glob.glob(os.path.join(d, "col_*_eta2.json")):
        r = json.load(open(f))
        out[round(float(r["delta_GHz"]), 4)] = r
    return out


def row(r):
    op = r.get("operating_point") or {}
    return {"ok": r.get("ok"), "t_g": op.get("t_g_ns"),
            "wp": 1e3 * float(op.get("wp_offset_GHz") or np.nan),
            "c": np.asarray(op.get("chirp_coeffs_GHz") or [], dtype=float),
            "F": (r.get("fidelity") or {}).get("F_avg"),
            "ic": r.get("infidelity_coherent"),
            "free": op.get("chirp_free_reason"),
            "err": (r.get("error") or {}).get("message")}


def main():
    out, src = sys.argv[1], sys.argv[2]
    ref = cols(os.path.join(src, "passA_fine", "columns"))
    print("# Ridge-only chirp validation (main 4c7f6f9)\n")
    for name in ("replay", "fresh"):
        new = cols(os.path.join(out, name, "columns"))
        print(f"## {name}\n")
        print("| delta (GHz) | w_p (GHz) | t_g stored -> new (ns) | wp_offset stored -> new "
              "(MHz) | max |d chirp| (MHz) | coherent 1-F stored -> new |")
        print("|---|---|---|---|---|---|")
        for d in sorted(new):
            a, b = row(ref[d]) if d in ref else None, row(new[d])
            if not b["ok"]:
                print(f"| {d:+.3f} | | FAILED: {b['err']} | | | |")
                continue
            dc = (1e3 * float(np.max(np.abs(a["c"] - b["c"])))
                  if a is not None and a["c"].size == b["c"].size else float("nan"))
            print(f"| {d:+.3f} | {1.75 + d:.3f} | {a['t_g']:.1f} -> {b['t_g']:.1f} | "
                  f"{a['wp']:+.3f} -> {b['wp']:+.3f} | {dc:.4f} | "
                  f"{a['ic']:.4f} -> {b['ic']:.4f} |")
        print()


if __name__ == "__main__":
    main()
