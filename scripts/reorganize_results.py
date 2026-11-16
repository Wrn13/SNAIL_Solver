"""Move results/ run folders into topic folders and rewrite every path reference (2026-11-12).

    results/<name>  ->  results/<topic>/<name>

References are rewritten (whole folder names only) in scripts/, src/, tests/, docs/, the
results READMEs/notes (*.md, *.txt) and the Claude memory notes. Provenance records
(*/provenance/*) are left as they are: they record what actually ran.

    reorganize_results.py [--only NAME,...] [--skip NAME,...] [--dry-run]

A folder that does not exist (already moved, or never there) is skipped.
"""
import argparse
import glob
import os
import re
import shutil

TOPICS = {
    "calibrated": ["drag_curve_1MHz_2026-10-23", "drag_curve_2GHz_2026-09-25",
                   "drag_curve_5MHz_2026-09-22", "drag_curve_kerrfree_eta2_16lvl_2026-11-06",
                   "calib_lowwp_2026-11-02", "calib_wp0p4_0p6_2026-11-03",
                   "replay24_1mhz_2026-11-03"],
    "leak_sweeps": ["leak_sweep_2026-10-29", "leak_sweep_24lvl_2026-10-29",
                    "leak_sweep_eta1p1_1p2_24lvl_2026-11-03", "leak_sweep_eta1p3_24lvl_2026-11-02",
                    "kerrfree_eta_2026-11-05"],
    "g4_scan": ["kf_g4_scan_eta2_2026-11-10", "kf_g4_scan_tq_eta2_2026-11-12"],
    "floquet": ["floquet_drag_check_2026-11-02", "floquet_peak_branches_2026-11-02",
                "floquet_peaks_2026-10-29", "floquet_peaks_kerrfree_2026-11-06",
                "floquet_wide_2026-10-28", "floquet_wide_kerrfree_2026-11-06"],
    "models": ["kerrfree_2026-11-04", "exact_snail_2026-11-04"],
    "levels": ["levels_convergence_2026-11-05", "levels_convergence_eta2_2026-11-06"],
    "other_device": ["asnail_10MHz_2026-10-26"],
    "studies": ["plateau_study"],
    # logs/ keeps its name; these join it
    "logs": ["chain_2026-11-06.log", "chain_kf_eta2_calib.log", "grid_logs"],
}
NEWNAME = {"grid_logs": "grid"}          # results/logs/grid -> results/logs/grid
MEMORY = os.path.expanduser("~/.claude/projects/-home-wcalphon-SNAIL-Solver/memory")


def text_files():
    pats = ["scripts/**/*", "src/**/*.py", "tests/**/*.py", "docs/**/*", "*.md",
            "results/**/*.md", "results/**/*.txt", os.path.join(MEMORY, "*.md")]
    seen = set()
    for p in pats:
        for f in glob.glob(p, recursive=True):
            if (os.path.isfile(f) and "/provenance/" not in f and f not in seen
                    and not f.endswith((".png", ".npz", ".h5", ".pyc", ".jsonl"))):
                seen.add(f)
                yield f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rewrite-only", action="store_true",
                    help="rewrite references for folders already moved (no moves)")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    skip = set(filter(None, a.skip.split(",")))
    moves = []
    for topic, names in TOPICS.items():
        for n in names:
            if (only and n not in only) or n in skip:
                continue
            if not a.rewrite_only and not os.path.exists(f"results/{n}"):
                continue
            moves.append((n, f"results/{topic}/{NEWNAME.get(n, n)}"))
    # rewrite references first (exact folder names, not followed by a name character). The
    # file list is rebuilt per folder, so files inside an already-moved folder are found.
    total = 0
    for n, dst in moves:
        files = list(text_files())
        rx = re.compile(r"results/" + re.escape(n) + r"(?![A-Za-z0-9_.-])"
                        if not n.endswith(".log") else r"results/" + re.escape(n))
        hits = 0
        for f in files:
            try:
                s = open(f).read()
            except (UnicodeDecodeError, OSError):
                continue
            s2, k = rx.subn(dst, s)
            if k:
                hits += k
                if not a.dry_run:
                    open(f, "w").write(s2)
        # relative links in results/README.md: (name) / [name](name)
        idx = "results/README.md"
        if os.path.exists(idx):
            s = open(idx).read()
            rel = dst[len("results/"):]
            s2, k = re.subn(r"\]\(" + re.escape(n) + r"([)/])", "](" + rel + r"\1", s)
            if k:
                hits += k
                if not a.dry_run:
                    open(idx, "w").write(s2)
        total += hits
        print(f"{'(dry) ' if a.dry_run else ''}{n} -> {dst}   {hits} references")
        if not a.dry_run and not a.rewrite_only:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(f"results/{n}", dst)
    print(f"{len(moves)} moves, {total} references rewritten")


if __name__ == "__main__":
    main()
