#!/usr/bin/env python
"""SNAIL-order ablation of the flux operating-point maps: g3+g4 vs g3+g4+g5 vs g3..g6.

    plot_flux_op_ablation.py OUT

Reads OUT/map_g34, OUT/map_g345 (scripts/flux_op_ablation.sh) and OUT/map (the full g3..g6 run,
scripts/flux_op_sweep.sh), on the points every model has. Writes to OUT/figs:
  ablation_summary.png        per |eta|: fraction of w_p with leak < 1e-3 and transfer > 0.9 vs flux, one line per model
  ablation_dleak_eta_<e>.png  log10(leak_model / leak_full) vs (w_p, flux) for g34 and g345
and prints, per |eta| and model, the median |log10 ratio| and how many good points change status.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flux_plot_style as S   # noqa: E402

S.apply()

MODELS = [("g34", "map_g34", "$g_3 + g_4$", S.ORANGE),
          ("g345", "map_g345", "$g_3 + g_4 + g_5$", S.AQUA),
          ("g3456", "map", "$g_3$–$g_6$ (full)", S.BLUE)]


def load(d):
    rows = {}
    for f in glob.glob(os.path.join(d, "s*gpu.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "leak" in r:
                rows[round(r["w_p_GHz"], 6)] = (r["leak"], r["transfer"])
    return rows


def main(out):
    meta = json.load(open(os.path.join(out, "devices", "flux_rows.json")))
    byTag = {r["tag"]: r for r in meta["rows"]}
    kf = [r["phi"] for r in meta["rows"] if abs(r["K_MHz"]) < 0.5]
    etas = sorted({os.path.basename(p) for _, sub, _, _ in MODELS
                   for p in glob.glob(os.path.join(out, sub, "eta_*"))})
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    summ = {}
    for et in etas:
        eta = float(et[4:].replace("p", "."))
        data = {}
        for key, sub, _, _ in MODELS:
            for d in glob.glob(os.path.join(out, sub, et, "phi_*")):
                rows = load(d)
                if rows:
                    data.setdefault(key, {})[os.path.basename(d)] = rows
        if len(data) < 2:
            continue
        tags = sorted(set.intersection(*[set(v) for v in data.values()]),
                      key=lambda t: byTag[t]["phi"])
        if not tags:
            continue
        common = {t: sorted(set.intersection(*[set(data[k][t]) for k in data])) for t in tags}
        summ[eta] = (data, tags, common)

    if not summ:
        print("no overlapping rows yet")
        return
    # summary: fraction of good w_p vs flux, small multiples per |eta|
    n = len(summ)
    cols = min(3, n)
    fig, axs = plt.subplots(-(-n // cols), cols, figsize=(4.6 * cols, 3.4 * -(-n // cols)),
                            squeeze=False, sharey=True, sharex=True)
    for ax, eta in zip(axs.flat, sorted(summ)):
        data, tags, common = summ[eta]
        phis = [byTag[t]["phi"] for t in tags]
        for key, _, label, color in MODELS:
            if key not in data:
                continue
            frac = [100 * np.mean([(data[key][t][w][0] < 1e-3) and (data[key][t][w][1] > 0.9)
                             for w in common[t]]) if common[t] else np.nan for t in tags]
            ax.plot(phis, frac, "o-", ms=4, lw=1.8, color=color, label=label)
        for p in kf:
            ax.axvline(p, color=S.INK2, lw=1, ls=":")
        ax.set_title(rf"$|\eta|$ = {eta:.1f}", loc="left")
        S.clean_axes(ax)
        ax.set_ylim(bottom=-0.1)
    for ax in axs[-1, :]:
        ax.set_xlabel(S.PHI)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"Usable $\omega_p$ (%)")
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    h, lab = axs.flat[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=S.INK2, lw=1, ls=":"))
    lab.append("Kerr-free bias (full model)")
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
    S.title_block(fig, "SNAIL-order ablation: usable pump frequencies vs flux bias",
                  r"Usable = leakage < $10^{-3}$ and transfer > 0.9 on the 10 MHz $\omega_p$ grid",
                  y=0.99, dy=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figs", "ablation_summary.png"))
    plt.close(fig)

    # per |eta|: log10(leak_model / leak_full) maps, and a text report
    for eta in sorted(summ):
        data, tags, common = summ[eta]
        if "g3456" not in data:
            continue
        wps = sorted({w for t in tags for w in common[t]})
        wi = {w: i for i, w in enumerate(wps)}
        others = [m for m in MODELS if m[0] in data and m[0] != "g3456"]
        fig, axs = plt.subplots(1, len(others), figsize=(6.5 * len(others), 5.6), squeeze=False, sharey=True)
        for ax, (key, _, label, _) in zip(axs[0], others):
            R = np.full((len(tags), len(wps)), np.nan)
            flips = 0
            for j, t in enumerate(tags):
                for w in common[t]:
                    lm, tm = data[key][t][w]
                    lf, tf = data["g3456"][t][w]
                    R[j, wi[w]] = np.log10(max(lm, 1e-9) / max(lf, 1e-9))
                    flips += ((lm < 1e-3 and tm > 0.9) != (lf < 1e-3 and tf > 0.9))
            im = ax.imshow(R, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-2, vmax=2,
                           extent=[wps[0], wps[-1], -0.5, len(tags) - 0.5], interpolation="nearest")
            ax.set_title(f"{label} only", loc="left")
            ax.set_xlabel(S.WP)
            ax.tick_params(axis="y", length=0)
            for p in kf:
                if p in [byTag[t]["phi"] for t in tags]:
                    ax.axhline([byTag[t]["phi"] for t in tags].index(p), color=S.INK, lw=1.2, ls=":")
            print(f"|eta| {eta:.1f} {label:9s}: {np.isfinite(R).sum()} pts, median |log10 ratio| "
                  f"{np.nanmedian(np.abs(R)):.3f}, >10x off at {np.mean(np.abs(R[np.isfinite(R)]) > 1):.1%}, "
                  f"good/bad status changes vs full: {flips}")
        cb = fig.colorbar(im, ax=axs[0].tolist(), extend="both", pad=0.02, fraction=0.04)
        cb.set_ticks([-2, -1, 0, 1, 2])
        cb.formatter = S.RATIO
        cb.update_ticks()
        cb.set_label("Leakage relative to full model\n(red: truncated model leaks more)")
        axs[0][0].set_yticks(range(len(tags)))
        axs[0][0].set_yticklabels([f"{byTag[t]['phi']:.4f}" if abs(byTag[t]["K_MHz"]) < 0.5
                                   else f"{byTag[t]['phi']:.2f}" for t in tags])
        axs[0][0].set_ylabel(S.PHI)
        S.title_block(fig, rf"Leakage change from dropping SNAIL orders, $|\eta|$ = {eta:.1f}",
                      r"Ratio leak(truncated) / leak($g_3$–$g_6$) per point; dotted row: Kerr-free bias",
                      y=0.95, dy=0.05)
        fig.savefig(os.path.join(out, "figs", f"ablation_dleak_eta_{eta:.1f}".replace(".", "p") + ".png"))
        plt.close(fig)
    print("figures ->", os.path.join(out, "figs"))


if __name__ == "__main__":
    main(sys.argv[1])
