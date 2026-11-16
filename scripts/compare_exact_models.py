"""Band-by-band comparison of the uncalibrated leakage sweeps: g4 = 0 Taylor, Kerr-free
Taylor (g4 = 3.54 MHz) and the exact SNAIL potential (alpha = 0.15, 0.20).

Usage:  compare_exact_models.py [OUT.txt]
"""
import glob
import json
import sys

import numpy as np

RUNS = {
    "g4=0": ["results/leak_sweeps/leak_sweep_eta1p3_24lvl_2026-11-02/s*of4.jsonl",
             "results/leak_sweeps/leak_sweep_24lvl_2026-10-29/**/*.jsonl"],
    "KF-Taylor": ["results/models/kerrfree_2026-11-04/s*of4.jsonl"],
    "exact a=0.15": ["results/models/exact_snail_2026-11-04/alpha015/s*of4.jsonl"],
    "exact a=0.20": ["results/models/exact_snail_2026-11-04/alpha020/s*of4.jsonl"],
}
BANDS = [(0.40, 0.50), (1.19, 1.34), (1.50, 1.75), (1.80, 1.95), (1.555, 1.592)]


def load(pats):
    d = {}
    for pat in pats:
        for f in glob.glob(pat, recursive=True):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r and r.get("levels", 24) == 24:
                    d.setdefault((round(r["w_p_GHz"], 3), round(r["eta"], 2)), r)
    return d


def main():
    data = {k: load(v) for k, v in RUNS.items()}
    ref = data["KF-Taylor"]
    lines = [f"{k}: {len(v)} points" for k, v in data.items()]
    for eta in (1.0, 1.3):
        lines.append(f"\n|eta| = {eta}: median leak (median peak n_c) on the KF-Taylor grid; "
                     "ratio = median point-by-point leak / KF-Taylor")
        lines.append(f"{'band (GHz)':>14} " + "".join(f"{k:>26}" for k in data))
        for lo, hi in BANDS:
            keys = [k for k in ref if k[1] == eta and lo - 1e-9 <= k[0] <= hi + 1e-9]
            row = f"{lo:.3f}-{hi:.3f} "
            for name, d in data.items():
                ks = [k for k in keys if k in d]
                if not ks:
                    row += f"{'-':>26}"
                    continue
                le = np.array([d[k]["leak"] for k in ks])
                nc = np.array([d[k]["n_c_max"] for k in ks])
                rk = np.median(le / np.maximum([ref[k]["leak"] for k in ks], 1e-12))
                row += f"{np.median(le):>10.2e} ({np.median(nc):4.2f}) x{rk:<6.2g}n={len(ks):<3d}"
            lines.append(row)
    txt = "\n".join(lines)
    print(txt)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(txt + "\n")


if __name__ == "__main__":
    main()
