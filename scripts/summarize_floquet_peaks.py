"""Table of the Floquet peak follow-up (floquet_peaks.py), re-judged offline.

Reads OUT/s*.jsonl, OUT/peaks.csv and the 32-level probe of the leakage sweep, and
writes OUT/summary.csv plus a printed table. Two corrections to the run's own verdict:

- chirp_needed_MHz replaces the run's chirp_MHz (max |Delta|/k before the crossing,
  which is just |Delta0|/k and overstates it). To keep the beat off zero for the whole
  ramp the pump must be shifted far enough to undo either side of the crossing, so
  the pump excursion needed is min(max |Delta| before eta*, max |Delta| after) / |k|.
- k = 0 processes (a static hybridisation, |110> with |101> near w_b = w_s) do not move
  with the pump, so no chirp reaches them.

Reliability flags:
    resolved     the leading partner holds >= SHARE_MIN of the leak and the 150 MHz
                 window keeps >= CAPTURE_MIN of both states over the ramp, so Delta is a
                 meaningful two-level beat
    converged    |eta| = 1 and the 32-level replay agrees with 24 levels to within
                 CONV_DEC decades (blank where there is no probe: |eta| > 1)

Verdicts (for resolved peaks): chirp, static (k = 0: move w_p), resonant (pinned on
resonance), drag (pinned, off-resonant within 4/t_g), far (the beat never comes within
the pulse bandwidth: this partner does not explain the peak). Unresolved peaks are
"unresolved".

Usage:  summarize_floquet_peaks.py [OUT] [PROBE_JSONL]
"""
import csv
import glob
import json
import os
import sys

import numpy as np

SHARE_MIN = 0.5
CAPTURE_MIN = 0.5
CONV_DEC = 0.2
SWEPT_MHZ = 10.0
GAP_MHZ = 2.0


def judge(r, p):
    eta = np.asarray(r["eta_grid"])
    d = np.asarray(p["beat_MHz"])
    bw = 4e3 / r["t_g_ns"]
    k = p["k"]
    need = None
    if p["kind"] == "cross" and p["eta_star"] is not None:
        j = int(np.searchsorted(eta, p["eta_star"]))
        before, after = np.abs(d[:max(j, 1)]), np.abs(d[j:]) if j < d.size else np.zeros(1)
        if k:
            need = float(min(before.max(), after.max())) / abs(k)
    if k == 0:
        v = "static"
    elif p["kind"] == "cross":
        v = "chirp"
    elif abs(p["sweep_MHz"]) < SWEPT_MHZ and abs(p["Delta0_MHz"]) < GAP_MHZ:
        v = "resonant"
    elif abs(p["sweep_MHz"]) < SWEPT_MHZ and p["min_abs_MHz"] <= bw:
        v = "drag"
    else:
        v = "far"
    return v, need, bw


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/floquet/floquet_peaks_2026-10-29"
    probe = (sys.argv[2] if len(sys.argv) > 2
             else "results/leak_sweeps/leak_sweep_24lvl_2026-10-29/probe_32lvl.jsonl")
    R = [json.loads(line) for p in sorted(glob.glob(os.path.join(out, "s*.jsonl")))
         for line in open(p)]
    leak24 = {(round(float(r["w_p_GHz"]), 6), float(r["eta"])): float(r["leak"])
              for r in csv.DictReader(open(os.path.join(out, "peaks.csv")))}
    l32 = {round(x["w_p_GHz"], 6): x["leak"] for x in map(json.loads, open(probe))}
    rows = []
    for r in sorted(R, key=lambda r: (r["eta"], r["w_p_GHz"])):
        p = r["processes"][0]
        key = (round(r["w_p_GHz"], 6), r["eta"])
        resolved = p["share"] >= SHARE_MIN and p["captured_min"] >= CAPTURE_MIN
        conv = ""
        if r["eta"] == 1.0 and key[0] in l32:
            conv = bool(abs(np.log10(l32[key[0]] / leak24[key])) <= CONV_DEC)
        v, need, bw = judge(r, p)
        rows.append(dict(
            w_p_GHz=r["w_p_GHz"], eta=r["eta"], leak=leak24[key], input=r["input"],
            partner=p["partner"], share=round(p["share"], 3), k=p["k"],
            Delta0_MHz=round(p["Delta0_MHz"], 1), Delta_pk_MHz=round(p["Delta_pk_MHz"], 1),
            sweep_MHz=round(p["sweep_MHz"], 1), eta_star=(None if p["eta_star"] is None
                                                          else round(p["eta_star"], 3)),
            kind=p["kind"], captured_min=round(p["captured_min"], 2),
            chirp_needed_MHz=None if need is None else round(need, 1),
            bandwidth_MHz=round(bw, 1), resolved=resolved, converged=conv,
            verdict=v if resolved else "unresolved"))
    path = os.path.join(out, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        flag = "" if x["converged"] in ("", True) else "  [not converged at 24 lvl]"
        es = "" if x["eta_star"] is None else f"{x['eta_star']:.2f}"
        cn = "" if x["chirp_needed_MHz"] is None else f"{x['chirp_needed_MHz']:.1f}"
        print(f"{x['w_p_GHz']:.3f} |eta|={x['eta']:g} leak={x['leak']:.1e} "
              f"{x['input']}->{x['partner']} ({x['share']:.0%}) k={x['k']:+d} "
              f"D0={x['Delta0_MHz']:+.0f} Dpk={x['Delta_pk_MHz']:+.0f} eta*={es:4s} "
              f"chirp={cn:5s} cap={x['captured_min']:.2f} {x['verdict']}{flag}")
    from collections import Counter
    print(Counter(x["verdict"] for x in rows))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
