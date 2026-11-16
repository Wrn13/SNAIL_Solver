"""Plot the uncalibrated leakage sweep (leak_sweep.py) and list its peaks.

Reads OUT/s*.jsonl and writes:

    OUT/figs/leak_vs_wp.png      dressed leakage vs w_p, one curve per peak |eta|, with the
                                 transfer below; landmark frequencies marked
    OUT/figs/leak_vs_wp_<lo>_<hi>.png   the same, zoomed per band
    OUT/peaks.csv                every leakage peak per |eta|: w_p, leak, prominence (decades),
                                 width (MHz), the dominant leaking input, top_max

A peak is a local maximum of log10(leak) with prominence >= PROM_DECADES and leak >=
LEAK_MIN. Peaks that drift with |eta| are swept by a Stark shift (the coupler's is ~
-100 |eta|^2 MHz); pinned ones are qubit-only processes -- the Floquet map tells which.

With a Floquet follow-up of these peaks (floquet_peaks.py + summarize_floquet_peaks.py,
its summary.csv), each identified peak at |eta| = 1 is annotated with its process,
input -> partner and photon count k. On the full band only the RES_TOP_FULL leakiest
resolved ones are labelled, kept RES_SEP_FULL apart; on the zooms every one with
partner share >= RES_SHARE_ZOOM, kept RES_SEP_ZOOM apart.

Coupler multiphoton resonances k w_p ~ n w_s (|000> -> |00n>, coupler_resonances.py from
the precomputed Floquet map) are shaded where the |eta| = 1 pulse sweeps through them,
blue for n = 1, green for n = 2 (k <= COUPLER_K2_MAX; the higher ones fragment where the
diabatic window loses the state), labelled along the bottom. They replace the bare
k w_p = w_s landmark lines.

Usage:  plot_leak_sweep.py [OUT] [FLOQUET_SUMMARY_CSV] [COUPLER_RESONANCES_JSON]
"""
import csv
import glob
import json
import os
import sys

import numpy as np

PROM_DECADES = 0.5
LEAK_MIN = 1e-3
TOP_WARN = 1e-3
RES_TOP_FULL, RES_SEP_FULL, RES_SHARE_FULL = 18, 0.04, 0.5      # GHz
RES_SEP_ZOOM, RES_SHARE_ZOOM = 0.006, 0.3
LABEL_Y, YMAX_ANNOT = 2.0, 2e3        # label strip above leak = 1 (log axis)
INPUTS = ("000", "100", "010", "110")
BANDS = ((0.01, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5))
W_S, W_A = 4.7, 3.5
LANDMARKS = ((W_S - W_A, "ω_b=ω_s"), (W_S / 2, "2ω_p=ω_s"), (W_S / 3, "3ω_p=ω_s"),
             (W_S / 4, "4ω_p=ω_s"), (W_A / 2, "2ω_p=ω_a"))
LANDMARKS_WITH_BANDS = ((W_S - W_A, "ω_b=ω_s"), (W_A / 2, "2ω_p=ω_a"))
COUPLER_K2_MAX = 8
COUPLER_MERGE_GHZ = 0.010
COUPLER_COLORS = {1: "#2a78d6", 2: "#1baf7a"}
COUPLER_FULL_K = {1: 12, 2: 8}          # label at most this k on the full band


def load(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "s*.jsonl"))):
        rows += [json.loads(line) for line in open(p) if line.strip()]
    etas = sorted({r["eta"] for r in rows})
    data = {}
    for e in etas:
        rs = sorted((r for r in rows if r["eta"] == e), key=lambda r: r["w_p_GHz"])
        data[e] = {k: np.array([r[k] for r in rs])
                   for k in ("w_p_GHz", "leak", "transfer", "F_avg", "top_max")}
        data[e]["leak_in"] = np.array([r["leak_in"] for r in rs])
    return data


def peaks(d):
    from scipy.signal import find_peaks, peak_widths
    wp = d["w_p_GHz"]
    y = np.log10(np.clip(d["leak"], 1e-9, None))
    idx, prop = find_peaks(y, prominence=PROM_DECADES, height=np.log10(LEAK_MIN))
    if not idx.size:
        return []
    w = peak_widths(y, idx, rel_height=0.5)[0]
    step = np.median(np.diff(wp)) * 1e3 if wp.size > 1 else 1.0
    out = []
    for k, i in enumerate(idx):
        out.append(dict(w_p_GHz=float(wp[i]), leak=float(d["leak"][i]),
                        prominence_dec=float(prop["prominences"][k]),
                        width_MHz=float(w[k] * step),
                        worst_input=INPUTS[int(np.argmax(d["leak_in"][i]))],
                        top_max=float(d["top_max"][i])))
    return out


def load_resonances(path):
    """Rows of a summarize_floquet_peaks.py summary.csv (|eta| = 1 only)."""
    rows = [r for r in csv.DictReader(open(path)) if float(r["eta"]) == 1.0]
    for r in rows:
        for k in ("w_p_GHz", "leak", "share"):
            r[k] = float(r[k])
        r["k"] = int(r["k"])
    return rows


def _ket(s):
    return f"|{s}⟩" if len(s) == 3 else f"|{s[0]}{s[1]},{s[2:]}⟩"


def annotate_resonances(ax, res, lo, hi):
    """Label identified peaks with their process (see module notes)."""
    import matplotlib.patheffects as pe
    full = lo is None
    share = RES_SHARE_FULL if full else RES_SHARE_ZOOM
    sep = RES_SEP_FULL if full else RES_SEP_ZOOM
    cand = [r for r in res if r["share"] >= share and (full or lo <= r["w_p_GHz"] <= hi)]
    cand.sort(key=lambda r: -r["leak"])
    picked = []
    for r in cand:
        if all(abs(r["w_p_GHz"] - q["w_p_GHz"]) >= sep for q in picked):
            picked.append(r)
        if full and len(picked) >= RES_TOP_FULL:
            break
    for r in picked:
        k = r["k"]
        txt = (f"{_ket(r['input'])}→{_ket(r['partner'])}, {k} photon"
               f"{'s' if abs(k) != 1 else ''}")
        ax.plot(r["w_p_GHz"], r["leak"], "o", ms=3.5, mfc="none", mec="#c0392b", mew=0.9,
                zorder=6)
        ax.plot([r["w_p_GHz"]] * 2, [r["leak"] * 1.15, LABEL_Y], color="#c0392b", lw=0.4,
                alpha=0.6, zorder=5)
        ax.text(r["w_p_GHz"], LABEL_Y * 1.1, txt, rotation=90, ha="center", va="bottom",
                fontsize=6 if full else 7, color="#c0392b", zorder=7,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    if picked:
        ax.axhspan(1.05, YMAX_ANNOT, color="white", zorder=4)          # label strip
        ax.axhline(1.0, color="0.6", lw=0.5, zorder=4)
    return picked


def load_coupler_bands(path):
    """coupler_resonances.json bands to draw: n = 1, n = 2 with k <= COUPLER_K2_MAX,
    fragments of one (n, k) closer than COUPLER_MERGE_GHZ merged."""
    raw = json.load(open(path))["bands"]
    keep = [b for b in raw if b["n"] == 1 or (b["n"] == 2 and b["k"] <= COUPLER_K2_MAX)]
    out = []
    for b in sorted(keep, key=lambda b: (b["n"], b["k"], b["lo_GHz"])):
        if out and (out[-1]["n"], out[-1]["k"]) == (b["n"], b["k"]) \
                and b["lo_GHz"] - out[-1]["hi_GHz"] <= COUPLER_MERGE_GHZ:
            out[-1]["hi_GHz"] = b["hi_GHz"]
        else:
            out.append(dict(n=b["n"], k=b["k"], lo_GHz=b["lo_GHz"], hi_GHz=b["hi_GHz"]))
    return out


def shade_coupler(ax, bands, lo, hi):
    """Shade every band in both panels; label (k w_p -> n w_s) along the leak panel's
    bottom."""
    import matplotlib.patheffects as pe
    full = lo is None
    placed = []
    for b in sorted(bands, key=lambda b: (b["n"], b["k"])):  # n = 1 labels win
        if not full and (b["hi_GHz"] < lo or b["lo_GHz"] > hi):
            continue
        c = COUPLER_COLORS[b["n"]]
        half = 0.001                                          # the map's 2 MHz step / 2
        for a in ax:
            a.axvspan(b["lo_GHz"] - half, b["hi_GHz"] + half, color=c, alpha=0.15, lw=0,
                      zorder=0)
        if full and b["k"] > COUPLER_FULL_K[b["n"]]:
            continue
        x = 0.5 * (b["lo_GHz"] + b["hi_GHz"])
        if any(abs(x - q) < (0.015 if full else 0.004) for q in placed):
            continue
        placed.append(x)
        lab = f"{b['k']}ω_p→{'' if b['n'] == 1 else b['n']}ω_s"
        ax[0].text(x, 1.5e-7, lab, rotation=90,
                   ha="center", va="bottom", fontsize=6.5 if full else 7.5, color=c,
                   zorder=7, path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def figure(data, path, lo=None, hi=None, res=None, coupler=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    etas = sorted(data)
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.2]})
    for n, e in enumerate(etas):
        d = data[e]
        m = np.ones_like(d["w_p_GHz"], bool)
        if lo is not None:
            m = (d["w_p_GHz"] >= lo) & (d["w_p_GHz"] <= hi)
        c = cmap(n / max(len(etas) - 1, 1))
        x = d["w_p_GHz"][m]
        ax[0].semilogy(x, np.clip(d["leak"][m], 1e-7, 1), lw=0.7, color=c, label=f"|η| = {e:g}")
        ax[1].plot(x, d["transfer"][m], lw=0.7, color=c)
        for p in peaks(d):
            if lo is None or lo <= p["w_p_GHz"] <= hi:
                ax[0].plot(p["w_p_GHz"], p["leak"], "v", ms=3, color=c)
    if res:
        annotate_resonances(ax[0], res, lo, hi)
    ax[0].set_ylabel("dressed leakage")
    ax[0].set_ylim(1e-7, YMAX_ANNOT if res else 1.5)
    ax[0].set_yticks([10.0 ** e for e in range(-7, 1)])
    ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8, ncol=len(etas),
                 frameon=False)
    ax[0].set_title("Uncalibrated pulse, t_g = t_g0(|η|): dressed leakage"
                    + ("" if lo is None else f"  ({lo:g}–{hi:g} GHz)"), loc="left", fontsize=10)
    ax[1].set_ylabel("transfer\n|⟨010|U|100⟩|²")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_xlabel("pump frequency ω_p / 2π (GHz)")
    if coupler:
        shade_coupler(ax, coupler, lo, hi)
    marks = LANDMARKS_WITH_BANDS if coupler else LANDMARKS
    for a in ax:
        for x, _ in marks:
            if lo is None or lo <= x <= hi:
                a.axvline(x, color="k", lw=0.5, ls=":")
    for x, lab in marks:
        if lo is None or lo <= x <= hi:
            ax[0].text(x, 1.5e-7, " " + lab, fontsize=7, ha="right", va="bottom",
                       rotation=90, color="0.25")
    if lo is not None:
        ax[0].set_xlim(lo, hi)
    else:
        ax[0].set_xlim(0.0, max(float(d["w_p_GHz"].max()) for d in data.values()))
    from matplotlib.ticker import MultipleLocator
    major, minor = (0.1, 0.02) if lo is None else (0.05, 0.01)      # GHz
    for a in ax:
        a.xaxis.set_major_locator(MultipleLocator(major))
        a.xaxis.set_minor_locator(MultipleLocator(minor))
        a.grid(True, which="major", axis="x", color="0.85", lw=0.5)
    ax[-1].tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/leak_sweeps/leak_sweep_2026-10-29"
    data = load(out)
    res = load_resonances(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    coupler = load_coupler_bands(sys.argv[3]) if len(sys.argv) > 3 else None
    figs = os.path.join(out, "figs")
    os.makedirs(figs, exist_ok=True)
    print(figure(data, os.path.join(figs, "leak_vs_wp.png"), res=res, coupler=coupler))
    for lo, hi in BANDS:
        print(figure(data, os.path.join(figs, f"leak_vs_wp_{lo:g}_{hi:g}.png"), lo, hi,
                     res=res, coupler=coupler))
    rows = []
    for e, d in sorted(data.items()):
        n = d["w_p_GHz"].size
        for p in peaks(d):
            rows.append(dict(eta=e, **p))
        print(f"|eta| = {e:g}: {n} points, median leak {np.median(d['leak']):.2e}, "
              f"{sum(1 for r in rows if r['eta'] == e)} peaks, "
              f"top_max > {TOP_WARN:g} at {int((d['top_max'] > TOP_WARN).sum())} points")
    path = os.path.join(out, "peaks.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["eta"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} peaks -> {path}")


if __name__ == "__main__":
    main()
