"""Dressed coupler self-Kerr K and w_01 for each device in a g4 scan (kf_g4_scan.sh).

For every OUT/g4_*/device.json: K = E(00,2) - 2 E(00,1) + E(00,0) of the full static
Hamiltonian (scripts/kerr_free_g4.kerr, same model leak_sweep.py evolves), at a few w_p
across the scan band. Writes OUT/kerr_table.json and prints a table.

Usage:  kf_g4_kerr_table.py OUT [--wp 1.55,1.75,1.95] [--levels 16]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--wp", default="1.55,1.75,1.95")
    ap.add_argument("--levels", type=int, default=16)
    a = ap.parse_args()
    wps = [float(x) for x in a.wp.split(",")]
    rows = []
    for dev in sorted(glob.glob(os.path.join(a.out, "g4_*", "device.json"))):
        os.environ["LEAK_DEVICE"] = dev
        import leak_sweep as L
        L.DEVICE = dev
        import kerr_free_g4 as K
        g4 = json.load(open(dev))["device"]["g4_GHz"]
        r = {"g4_MHz": 1e3 * g4, "device": dev, "K_MHz": {}, "w01_GHz": {}}
        for wp in wps:
            k, w = K.kerr(wp, a.levels, g4)
            r["K_MHz"][f"{wp:.3f}"] = 1e3 * k
            r["w01_GHz"][f"{wp:.3f}"] = w
        rows.append(r)
        print(f"g4 = {1e3 * g4:.2f} MHz: K = "
              + ", ".join(f"{v:+.2f}" for v in r["K_MHz"].values())
              + f" MHz at w_p = {a.wp} GHz", flush=True)
    json.dump({"levels": a.levels, "w_p_GHz": wps, "rows": rows},
              open(os.path.join(a.out, "kerr_table.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
