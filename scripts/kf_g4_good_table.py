"""Per g4: how many pump frequencies give a good uncalibrated gate (leakage < --good).

Counts over the scan's 1 MHz grid, w_p = 0.010..2.000 GHz (1991 points per g4), split into
the low range 0.010..1.499 (1490) and the calibration band 1.500..2.000 (501). "Good" =
leakage < 1e-2 (default); overheated points (top_max > 1e-3) are counted separately -- all
of them are bad (levels_check). A g4 with missing rows is marked incomplete.

Writes OUT/good_frequencies.csv and OUT/good_frequencies.md.

Usage:  kf_g4_good_table.py OUT [--good 1e-2]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


def rows(files):
    d = {}
    for f in files:
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                d[round(r["w_p_GHz"], 3)] = (r["leak"], r["top_max"])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--good", type=float, default=1e-2)
    ap.add_argument("--hot", type=float, default=1e-3)
    a = ap.parse_args()
    try:
        K = {round(r["g4_MHz"], 2): np.mean(list(r["K_MHz"].values()))
             for r in json.load(open(os.path.join(a.out, "kerr_table.json")))["rows"]}
    except (OSError, ValueError):
        K = {}
    table = []
    for d in glob.glob(os.path.join(a.out, "g4_*")):
        g = os.path.basename(d)
        g4 = float(g.split("_")[1].replace("p", "."))
        # rows may sit in g4_<g>/ (any w_p) and/or lowwp/g4_<g>/; split by w_p afterwards
        allrows = rows(glob.glob(os.path.join(d, "s*of*.jsonl"))
                       + glob.glob(os.path.join(a.out, "lowwp", g, "s*of*.jsonl")))
        band = {w: v for w, v in allrows.items() if 1.5 - 1e-9 <= w <= 2.0 + 1e-9}
        low = {w: v for w, v in allrows.items() if 0.010 - 1e-9 <= w < 1.5 - 1e-9}
        allr = {**low, **band}
        good = lambda R: sum(1 for lk, _ in R.values() if lk < a.good)
        hot = sum(1 for _, tp in allr.values() if tp > a.hot)
        best = min(allr.items(), key=lambda kv: kv[1][0]) if allr else (np.nan, (np.nan, 0))
        table.append(dict(g4_MHz=g4, K_MHz=K.get(round(g4, 2), np.nan),
                          good_total=good(allr), n_total=len(allr),
                          good_low=good(low), n_low=len(low),
                          good_band=good(band), n_band=len(band),
                          overheated=hot, best_leak=best[1][0], best_w_p_GHz=best[0],
                          complete=(len(low) == 1490 and len(band) == 501)))
    table.sort(key=lambda r: r["g4_MHz"])
    with open(os.path.join(a.out, "good_frequencies.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    L = [f"# Good pump frequencies per g4 (uncalibrated gate, |eta| = 2.0, 16 levels; good = leakage < {a.good:g})",
         "",
         "Counts of 1 MHz grid points. Low = 0.010-1.499 GHz (1490 pts), band = 1.500-2.000 GHz (501 pts).",
         "",
         "| g4 (MHz) | K (MHz) | good, all | % of 1991 | good, low | good, band | overheated | best leakage | at ω_p (GHz) | note |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        note = "" if r["complete"] else f"incomplete ({r['n_low']}+{r['n_band']} of 1490+501)"
        if abs(r["g4_MHz"] - 3.54) < 1e-9:
            note = ("Kerr-free; " + note).rstrip("; ")
        L.append(f"| {r['g4_MHz']:.2f} | {r['K_MHz']:+.1f} | {r['good_total']} | "
                 f"{100 * r['good_total'] / 1991:.1f} | {r['good_low']} | {r['good_band']} | "
                 f"{r['overheated']} | {r['best_leak']:.1e} | {r['best_w_p_GHz']:.3f} | {note} |")
    open(os.path.join(a.out, "good_frequencies.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
