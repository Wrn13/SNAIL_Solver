"""Compile a finished floquet_peaks.py run into the precomputed resonance list that
snail_solver.floquet_drag reads.

One record per (peak, partner): the pump, the pulse it was tracked for (|eta|_pk,
t_g, levels), the input and partner states, the partner's share of the replayed leak,
the pump count k, the tracked dressed beat Delta_k(|eta|) on its grid (MHz), and the
run's crossing / capture diagnostics. Records are copied, not recomputed; each also
gets ``eligible`` / ``reason`` from ``floquet_drag.eligible`` for a quick look.

Usage:  build_resonance_table.py [PEAKS_DIR] [OUT_JSON]
        (default results/floquet/floquet_peaks_2026-10-29 -> PEAKS_DIR/resonances.json)
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from snail_solver import floquet_drag as FD  # noqa: E402

KEEP = ("partner", "share", "k", "beat_MHz", "kind", "eta_star", "min_abs_MHz",
        "captured_min", "Delta0_MHz", "Delta_pk_MHz", "sweep_MHz")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/floquet/floquet_peaks_2026-10-29"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(src, "resonances.json")
    runs = [json.loads(line) for p in sorted(glob.glob(os.path.join(src, "s*.jsonl")))
            for line in open(p)]
    records = []
    for r in sorted(runs, key=lambda r: (r["eta"], r["w_p_GHz"])):
        for p in r["processes"]:
            rec = {"w_p_GHz": r["w_p_GHz"], "eta_peak": r["eta_peak"], "t_g_ns": r["t_g_ns"],
                   "levels": r["levels"], "steps": r["steps"], "input": r["input"],
                   "eta_grid": r["eta_grid"], **{k: p[k] for k in KEEP}}
            ok, why = FD.eligible(rec)
            rec["eligible"], rec["reason"] = ok, why
            records.append(rec)
    table = {"source": os.path.abspath(src), "n_records": len(records),
             "note": "Floquet-tracked beats Delta_k = E_f - E_i - k w_p (MHz) on eta_grid; "
                     "see snail_solver/floquet_drag.py", "records": records}
    with open(out, "w") as f:
        json.dump(table, f)
    n_ok = sum(r["eligible"] for r in records)
    print(f"{len(records)} records ({len(runs)} peaks), {n_ok} eligible for DRAG -> {out}")
    from collections import Counter
    print(Counter(r["reason"].split(" ")[0] or "eligible" for r in records))


if __name__ == "__main__":
    main()
