#!/usr/bin/env python
"""Device files for the SNAIL-order g4 scan: fixed SNAIL frequency and g3 (a flux device), g4 varied,
with g5 / g6 fixed per model.

    python scripts/make_g4_order_devices.py --base DEV.json --out OUT \
        --g4 -1.5:4.5:0.5 --models "g34:0:0 g345_a:-0.15:0 ..."   (model:g5_MHz:g6_MHz)

Each model also gets its own Kerr-free row, g4_kf: the g4 at which the SNAIL's dressed self-Kerr
(scripts/snail_kerr_vs_flux.kerr, g3..g6 all orders, 60 levels) is zero for that model's g3, g5, g6.
Units are linear (GHz / MHz), as in the g_n table; the coupler code multiplies by 2 pi once.

Writes OUT/<model>/g4_<v>/device.json (g4 -1.5 -> g4_m1p50) and OUT/rows.json.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snail_kerr_vs_flux import kerr   # noqa: E402


def tag(g4):
    return "g4_" + (f"{g4:.2f}" if g4 >= 0 else f"m{-g4:.2f}").replace(".", "p")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--g4", required=True, help="lo:hi:step in MHz")
    ap.add_argument("--models", required=True, help="space-separated name:g5_MHz:g6_MHz")
    a = ap.parse_args()
    base = json.load(open(a.base))
    dev0 = base["device"]
    w = dev0["coupler_freq_GHz"] * 1e3
    g3 = dev0["g3_GHz"] * 1e3
    lo, hi, st = (float(v) for v in a.g4.split(":"))
    grid = [round(lo + st * k, 4) for k in range(int(round((hi - lo) / st)) + 1)]
    rows = []
    for spec in a.models.split():
        name, g5, g6 = spec.split(":")
        g5, g6 = float(g5), float(g6)
        K = lambda g4: kerr(w, [g3, g4, g5, g6], 60)[0]
        g4_kf = round(brentq(K, -5.0, 10.0, xtol=1e-6), 4)
        for g4 in grid + [g4_kf]:
            d = copy.deepcopy(base)
            d["device"].update(g4_GHz=g4 / 1e3, g5_GHz=g5 / 1e3, g6_GHz=g6 / 1e3)
            k_snail, w01 = kerr(w, [g3, g4, g5, g6], 60)
            d["g4_order_scan"] = dict(model=name, g3_MHz=g3, g4_MHz=g4, g5_MHz=g5, g6_MHz=g6,
                                      K_snail_MHz=k_snail, w01_snail_GHz=w01 / 1e3,
                                      kerr_free_row=g4 == g4_kf, base=a.base)
            d["note"] = (f"[g4 order scan, model {name}: g4 {g4} MHz, g5 {g5} MHz, g6 {g6} MHz; "
                         f"SNAIL freq and g3 from the base device] " + base.get("note", ""))
            p = os.path.join(a.out, name, tag(g4), "device.json")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(d, open(p, "w"), indent=1)
            rows.append(dict(tag=tag(g4), **d["g4_order_scan"]))
        print(f"{name}: g5 {g5:+.3f}, g6 {g6:+.4f} MHz, Kerr-free g4 {g4_kf:.4f} MHz, "
              f"{len(grid) + 1} rows")
    json.dump(dict(base=a.base, coupler_freq_GHz=w / 1e3, g3_MHz=g3, rows=rows),
              open(os.path.join(a.out, "rows.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
