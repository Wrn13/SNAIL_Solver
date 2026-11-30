"""Chirp vs bare (stored, mistuned carrier) vs bare at the ridge carrier.

    compare_bare_at_ridge.py BARE_AT_RIDGE.json CURVES.json [OUT.txt]

CURVES is curves_nodrag_ridge_tracked.json (its "chirp+DRAG" trace is the chirp-only
gate in that no-DRAG pass). Coherent 1-F throughout (closed system).
"""
import json
import math
import sys

new = {round(r["delta_GHz"] * 1e3): r for r in json.load(open(sys.argv[1]))}
cur = {round(r["delta_GHz"] * 1e3): r for r in json.load(open(sys.argv[2]))}
lines = []
p = lines.append
p(f"{'delta':>6} {'carrier':>8} {'stored':>8} | {'1-F chirp':>10} {'bare old':>10} "
  f"{'bare ridge':>10} | {'old/chirp':>9} {'ridge/chirp':>11} | "
  f"{'leak chirp':>10} {'leak ridge':>10} | {'tg chirp':>8} {'tg ridge':>8}")
ratios_old, ratios_new, sel = [], [], []
for d in sorted(new):
    n, c = new[d], cur.get(d)
    if n.get("F_avg") is None or not c or not c.get("ok"):
        continue
    tc, tb = (c["traces"] or {}).get("chirp+DRAG"), (c["traces"] or {}).get("bare")
    if not tc or not tb or c.get("chirp_excluded"):
        continue
    fc, fo, fn = 1 - tc["F_avg"], 1 - tb["F_avg"], 1 - n["F_avg"]
    ro, rn = fo / fc, fn / fc
    ratios_old.append(ro)
    ratios_new.append(rn)
    sel.append(d)
    p(f"{d:6d} {n['carrier_ridge_MHz']:+8.3f} {n['stored_wp_offset_MHz']:+8.3f} | "
      f"{fc:10.3e} {fo:10.3e} {fn:10.3e} | {ro:9.2f} {rn:11.2f} | "
      f"{tc['leakage']:10.2e} {n['leakage']:10.2e} | {tc['t_g_ns']:8.1f} {n['t_g_ns']:8.1f}")


def summ(name, r):
    s = sorted(r)
    g = math.exp(sum(map(math.log, r)) / len(r))
    return (f"{name}: n={len(r)} median {s[len(s) // 2]:.2f}x geomean {g:.2f}x "
            f"chirp better in {sum(x > 1 for x in r)}/{len(r)}, "
            f"by >20% in {sum(x > 1.2 for x in r)}/{len(r)}")


p("")
p(summ("bare(stored carrier) / chirp", ratios_old))
p(summ("bare(ridge carrier)  / chirp", ratios_new))
for lo, hi, lab in ((-155, -95, "clean band -155..-95"), (35, 95, "clean band +35..+95")):
    rr = [r for d, r in zip(sel, ratios_new) if lo <= d <= hi]
    if rr:
        p(summ(f"  ridge/chirp, {lab}", rr))
txt = "\n".join(lines)
print(txt)
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(txt + "\n")
