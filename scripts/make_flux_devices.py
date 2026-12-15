#!/usr/bin/env python
"""Device files for a SNAIL flux operating-point sweep, one per flux bias, from a g_n table.

Each device is TEMPLATE with the SNAIL replaced by the table's row at that flux:
coupler_freq_GHz = freq_GHz, g3..g6 = g3..g6_MHz / 1e3 (linear interpolation between table rows
for fluxes off the grid, e.g. the Kerr-free point). Everything else (qubits, lambda, levels,
"transmon_quartic") is the template's. The SNAIL's dressed self-Kerr (scripts/snail_kerr_vs_flux.py,
g3-g6 all orders) is stored with each row for the plots.

    python scripts/make_flux_devices.py --table CSV --template DEV.json --out OUT \
        --flux 0.52:0.70:0.002 [--extra 0.54534] [--q1 3.5]

Writes OUT/phi_<flux>/device.json (flux tag 0.5453 -> phi_0p5453) and OUT/flux_rows.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snail_kerr_vs_flux import kerr   # noqa: E402


def tag(phi):
    return "phi_" + f"{phi:.4f}".replace(".", "p")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flux", required=True, help="lo:hi:step in Phi/Phi0")
    ap.add_argument("--extra", default="", help="comma list of extra fluxes (e.g. Kerr-free)")
    ap.add_argument("--q1", type=float, default=3.5, help="qubit A frequency (GHz)")
    a = ap.parse_args()

    with open(a.table) as fh:
        circuit = fh.readline().strip().lstrip("# ")
    d = np.genfromtxt(a.table, delimiter=",", skip_header=1, names=True)
    x = d["phi_ext_over_2pi"]
    lo, hi, st = (float(v) for v in a.flux.split(":"))
    phis = [round(lo + k * st, 6) for k in range(int(round((hi - lo) / st)) + 1)]
    phis += [round(float(v), 6) for v in a.extra.split(",") if v.strip()]
    phis = sorted(set(phis))
    tmpl = json.load(open(a.template))
    rows = []
    for phi in phis:
        if not x.min() <= phi <= x.max():
            raise SystemExit(f"flux {phi} outside the table")
        g = {k: float(np.interp(phi, x, d[k])) for k in
             ("freq_GHz", "g3_MHz", "g4_MHz", "g5_MHz", "g6_MHz")}
        K, w01 = kerr(g["freq_GHz"] * 1e3, [g["g3_MHz"], g["g4_MHz"], g["g5_MHz"], g["g6_MHz"]], 60)
        dev = json.loads(json.dumps(tmpl))
        b = dev["device"]
        b["coupler_freq_GHz"] = g["freq_GHz"]
        for n in (3, 4, 5, 6):
            b[f"g{n}_GHz"] = g[f"g{n}_MHz"] / 1e3
        b["transmon_quartic"] = True
        b["qubit_freqs_GHz"] = [a.q1, b["qubit_freqs_GHz"][1]]
        dev["note"] = (f"SNAIL flux operating point Phi/Phi0 = {phi:.6f} from {os.path.basename(a.table)} "
                       f"({circuit}); coupler_freq, g3..g6 from that row; SNAIL self-Kerr "
                       f"(g3-g6 all orders) {K:.3f} MHz")
        dev["flux_point"] = {"phi_over_2pi": phi, "table": a.table, "K_snail_MHz": K,
                             "w01_snail_GHz": w01 / 1e3, **g}
        p = os.path.join(a.out, tag(phi))
        os.makedirs(p, exist_ok=True)
        json.dump(dev, open(os.path.join(p, "device.json"), "w"), indent=1)
        rows.append({"tag": tag(phi), "phi": phi, "K_MHz": K, "w01_GHz": w01 / 1e3, **g})
    json.dump({"table": a.table, "circuit": circuit, "template": a.template, "q1_GHz": a.q1,
               "rows": rows}, open(os.path.join(a.out, "flux_rows.json"), "w"), indent=1)
    print(f"{len(rows)} devices in {a.out}: Phi {phis[0]:.4f}..{phis[-1]:.4f}, "
          f"g3 {min(r['g3_MHz'] for r in rows):.1f}..{max(r['g3_MHz'] for r in rows):.1f} MHz, "
          f"w_s {min(r['freq_GHz'] for r in rows):.3f}..{max(r['freq_GHz'] for r in rows):.3f} GHz")


if __name__ == "__main__":
    main()
