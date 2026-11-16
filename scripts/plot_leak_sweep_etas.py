"""plot_leak_sweep.py's figures for a chosen set of |eta|, merged from several sweeps.

The 24-level sweeps were run in pieces (|eta| = 1, 1.4, 1.8, 2.2, 2.6 in
results/leak_sweeps/leak_sweep_24lvl_2026-10-29; 1.3 and 1.1, 1.2 in their own directories). This
merges them, keeps only ETAS, and draws the full-band and per-band figures with the
Floquet labels (no coupler bands) into FIGDIR, so the source sweeps' figs/ and
peaks.csv are left as they are.

Usage:  plot_leak_sweep_etas.py FIGDIR SWEEP_DIR[,SWEEP_DIR...] [--etas 1,1.1,1.2,1.3,1.4]
            [--summary results/floquet/floquet_peaks_2026-10-29/summary.csv]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_leak_sweep as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figdir")
    ap.add_argument("sweeps")
    ap.add_argument("--etas", default="1,1.1,1.2,1.3,1.4")
    ap.add_argument("--summary", default="results/floquet/floquet_peaks_2026-10-29/summary.csv")
    a = ap.parse_args()
    keep = [float(x) for x in a.etas.split(",")]
    data = {}
    for d in a.sweeps.split(","):
        if os.path.isdir(d):
            data.update(P.load(d))
    data = {e: v for e, v in data.items() if any(abs(e - k) < 1e-9 for k in keep)}
    missing = [k for k in keep if not any(abs(e - k) < 1e-9 for e in data)]
    res = P.load_resonances(a.summary) if os.path.exists(a.summary) else None
    os.makedirs(a.figdir, exist_ok=True)
    print(P.figure(data, os.path.join(a.figdir, "leak_vs_wp.png"), res=res))
    for lo, hi in P.BANDS:
        print(P.figure(data, os.path.join(a.figdir, f"leak_vs_wp_{lo:g}_{hi:g}.png"), lo, hi,
                       res=res))
    for e, d in sorted(data.items()):
        print(f"|eta| = {e:g}: {d['w_p_GHz'].size} points")
    if missing:
        print(f"no data yet for |eta| = {', '.join(f'{k:g}' for k in missing)}")


if __name__ == "__main__":
    main()
