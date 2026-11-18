"""Flag the chirp-free columns whose chirp was never measured, from the stored verdicts.

    backfill_chirp_exclusions.py RUNDIR [--passes NAME,...] [--suffix _flagged]

A column can carry no chirp for two reasons that look identical in the output and
demand opposite treatment:

  * NO SHIFT TO CHIRP -- the measured ridge swings a negligible fraction of the
    resonance half-width (``no_measurable_shift``). `chirp == bare` is a RESULT.
  * a chirp COULD NOT BE MEASURED -- the ridge railed or had no usable row
    (``railed_ridge`` / ``no_usable_ridge``). `chirp == bare` is an ARTEFACT;
    averaging it in at 1.00x drags the chirp's benefit down exactly where the chirp
    does the most work.

Each column recorded its own verdict (``operating_point.chirp_free_reason``) when it
ran; this maps it onto the three classes, adds the coupler-occupation flag, and writes
flagged copies beside the curves files, never in place. `chirp_excluded` is what
paired_gain_table.py and plot_drag_curves.py read. NO SOLVES.
"""
import argparse
import glob
import json
import os

LEGIT = "no_measurable_shift"
UNMEASURABLE = "unmeasurable_chirp"
RAILED = "railed_ridge"

#: Coupler occupation above which 9 coupler levels cannot represent the state: leakage
#: off the top of the ladder is uncharged, so 1-F reads too GOOD (the 7-level run was
#: 3x optimistic at ~0.85 photons). Flagged, not dropped: the column still locates a
#: resonance, it just cannot be quoted as a fidelity.
N_COUPLER_SEVERE = 0.5


def excursion_frac(col):
    """The ridge's swing over the half-width 1/(2 t_g), or None when not stored."""
    op = col.get("operating_point") or {}
    exc, t_g = (col.get("chirp") or {}).get("excursion_MHz"), op.get("t_g_ns")
    if exc is None or not t_g:
        return None
    return abs(float(exc)) / (1e3 / (2.0 * float(t_g)))


def _key(r):
    return (round(float(r["target_eta"]), 2), round(float(r["delta_GHz"]) * 1e3))


#: curves file -> the pass directory it was built from. A pass not on disk is skipped.
PASSES = {"curves_nodrag_ridge": "passA_ridge",
          "curves_subharmleak_ridge": "passC_ridge",
          # the ridge run with the 9 tracked columns re-solved (same pass dirs)
          "curves_nodrag_ridge_tracked": "passA_ridge",
          "curves_subharmleak_ridge_tracked": "passC_ridge",
          # the same, re-measured on a finer offset grid (scripts/run_5mhz_fine.sh)
          "curves_nodrag_fine": "passA_fine",
          "curves_subharmleak_fine": "passC_fine"}

#: Each column records its own verdict; map it onto the three classes.
RIDGE_REASON = {"no_measurable_shift": LEGIT,
                "railed_ridge": RAILED,
                "no_usable_ridge": UNMEASURABLE}


def _columns(rundir, passes=None):
    """Every readable per-column record of every pass (or of `passes` only)."""
    for name, sub in PASSES.items():
        if passes is not None and name not in passes:
            continue
        for path in glob.glob(os.path.join(rundir, sub, "columns", "*.json")):
            try:
                col = json.load(open(path))
            except (OSError, ValueError):
                continue
            yield col


def coupler_load(rundir, passes=None):
    """{(eta, delta_mhz): n_coupler} from the per-column records."""
    out = {}
    for col in _columns(rundir, passes):
        n = col.get("n_coupler")
        if n is not None:
            key = _key(col)
            out[key] = max(float(n), out.get(key, 0.0))
    return out


def classify(rundir, passes=None):
    """{(eta, delta_mhz): (reason, frac)} for every CHIRP-FREE column in the run."""
    out = {}
    for col in _columns(rundir, passes):
        op = col.get("operating_point") or {}
        if not op.get("chirp_free"):
            continue
        key = _key(col)
        frac = excursion_frac(col)
        reason = RIDGE_REASON.get(op.get("chirp_free_reason"), UNMEASURABLE)
        # Every pass holds the column; any one failing to measure a chirp is enough.
        prev = out.get(key)
        if prev is None or (prev[0] == LEGIT and reason != LEGIT):
            out[key] = (reason, frac)
    return out


def apply_to(curves_path, cls, load, out_path, n_severe):
    rows = json.load(open(curves_path))
    n = {LEGIT: 0, UNMEASURABLE: 0, RAILED: 0}
    n_trunc = 0
    for r in rows:
        key = _key(r)
        nc = load.get(key)
        if nc is not None:
            r["n_coupler"] = nc
            r["coupler_truncated"] = bool(nc > n_severe)
            n_trunc += bool(nc > n_severe)
        hit = cls.get(key)
        if hit is None:
            continue
        reason, frac = hit
        r["chirp_free_reason"] = reason
        r["chirp_excursion_frac_linewidth"] = frac
        r["chirp_excluded"] = reason != LEGIT
        n[reason] += 1
    json.dump(rows, open(out_path, "w"), indent=1)
    return n, len(rows), n_trunc


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rundir")
    ap.add_argument("--suffix", default="_flagged",
                    help="written beside each curves file [_flagged]")
    ap.add_argument("--n-coupler-severe", type=float, default=N_COUPLER_SEVERE,
                    help=f"coupler occupation above which the column is flagged "
                         f"`coupler_truncated`: 9 levels cannot represent it and "
                         f"1-F reads too good [{N_COUPLER_SEVERE:g}]")
    ap.add_argument("--passes", default=None,
                    help="comma list of curves names to judge and flag (default: "
                         "all)")
    args = ap.parse_args()
    passes = (None if not args.passes
              else [n for n in args.passes.split(",") if n])

    cls = classify(args.rundir, passes)
    load = coupler_load(args.rundir, passes)
    if not cls:
        raise SystemExit(f"no chirp-free columns found under {args.rundir}")

    print(f"chirp-free columns found: {len(cls)}")
    for reason, label in ((LEGIT, "genuinely chirp-free -> keep at 1.00x"),
                          (UNMEASURABLE, "chirp existed, not measured -> EXCLUDE"),
                          (RAILED, "ridge railed -> EXCLUDE")):
        hits = sorted((k[0], k[1], v[1]) for k, v in cls.items() if v[0] == reason)
        if not hits:
            continue
        print(f"\n  {label}  ({len(hits)})")
        for eta, dm, frac in hits:
            f = "   --  " if frac is None else f"{frac:6.1%}"
            print(f"    eta={eta:<4} delta={dm:+5d} MHz   excursion {f}")

    for name in (passes or PASSES):
        src = os.path.join(args.rundir, f"{name}.json")
        if not os.path.exists(src):
            print(f"\n{src}: missing -- skipped")
            continue
        dst = os.path.join(args.rundir, f"{name}{args.suffix}.json")
        n, total, n_trunc = apply_to(src, cls, load, dst, args.n_coupler_severe)
        print(f"\n{os.path.basename(dst)}: {total} rows, flagged "
              f"{n[LEGIT]} legit + {n[UNMEASURABLE]} unmeasurable + {n[RAILED]} railed"
              f"; {n_trunc} coupler-truncated (n_coupler > "
              f"{args.n_coupler_severe:g})")


if __name__ == "__main__":
    main()
