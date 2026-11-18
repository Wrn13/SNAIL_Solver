"""
tune_up_plots.py
================

Figures for :mod:`snail_solver.tune_up`, drawn from its stored results only (no solves):

* :func:`plot_eta_vs_ns`        -- ``verify_eta_matches_ns``: peak |eta| vs sqrt(ns)
* :func:`plot_rabi_table`       -- step 1: every chevron, the ridge, leakage vs drive
* :func:`plot_chirp_ridge`      -- the chirp's pump trajectory over the Rabi map
* :func:`plot_post_chirp_table` -- ``post_chirp_table``: chirped vs flat across drive
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np

from snail_solver.tune_up import TWO_PI, _shape_envelope

#: Palette colours fixed by ROLE in every panel: Lorentzian blue, parabolic vertex
#: orange, ink grey, leakage aqua.
_C_LORENTZ = "#2a78d6"
_C_VERTEX = "#eb6834"
_C_INK = "#52514e"
_C_LEAK = "#1baf7a"


def _pyplot():
    """Headless pyplot with the literature style applied when available."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from snail_solver.plot_results import set_literature_style
        set_literature_style()
    except Exception:                                        # style is a nicety
        pass
    return plt


def _savefig(fig, out: str) -> str:
    """Write `fig` to `out` (creating its directory), close it, return `out`."""
    import matplotlib.pyplot as plt
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_rabi_table(table: Dict[str, Any], out: str = "figs/rabi_chevrons.png",
                    title: Optional[str] = None) -> str:
    """Render the Rabi sweep: every chevron, its envelope fit, and the shift curve.

    One row per drive strength: the raw chevron; the leakage raster
    (``P_leak = norm - P01 - P10``) on the same grid; the Rabi oscillation on resonance
    and one HWHM off (if the on-resonance trace doesn't reach 1 and come back, there
    is no well-defined centre); and the max-over-time envelope with its Lorentzian.
    Centre and parabolic vertex are drawn together because their disagreement is the
    diagnostic of a non-two-level lineshape. Bottom band: resonance vs |eta| with the
    fitted law, and leakage vs |eta|.

    Accepts the partial table carried by :class:`RabiFitError`. Returns the path.
    """
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap

    chevrons = list(table.get("chevrons", []))
    if not chevrons:
        raise ValueError("no chevrons to plot")
    eta = np.asarray(table["eta"], dtype=float)
    # A replayed table has no ridge of its own until step 1b writes one back.
    ridge = np.asarray(table.get("delta_MHz", np.full(eta.size, np.nan)), dtype=float)
    leakage = np.asarray(table.get("leakage", np.full(eta.size, np.nan)), dtype=float)
    n = len(chevrons)
    # Single-hue ramp for leakage rasters: color follows the entity (leakage is
    # always _C_LEAK), rather than a second multi-hue map competing with viridis.
    leak_cmap = LinearSegmentedColormap.from_list("leak", ["#ffffff", _C_LEAK])

    fig = plt.figure(figsize=(21.0, 2.9 * n + 3.4), layout="constrained")
    gs = fig.add_gridspec(n + 1, 4, width_ratios=[1.0, 1.0, 0.95, 1.1],
                          height_ratios=[2.9] * n + [3.4])
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(4)]
                     for r in range(n)])
    for i, ch in enumerate(chevrons):
        ax0, axL, axt, ax1 = axes[i, 0], axes[i, 1], axes[i, 2], axes[i, 3]
        off = np.asarray(ch["offsets_GHz"], dtype=float) * 1e3
        m = np.asarray(ch["metric"], dtype=float)
        cen, vtx = ch["fit"]["center_GHz"] * 1e3, ch["fit"]["vertex_GHz"] * 1e3
        dropped = ch.get("dropped")
        leak_env = np.asarray(ch.get("leak_at_metric", np.full_like(off, np.nan)),
                              dtype=float)

        if "P10" in ch:
            # sequential magnitude -> one perceptually uniform ramp, pinned to [0, 1]
            # so every row is directly comparable to every other
            mesh = ax0.pcolormesh(off, np.asarray(ch["times_ns"], dtype=float),
                                  np.asarray(ch["P10"], dtype=float).T,
                                  shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            fig.colorbar(mesh, ax=ax0, label=r"$P(|10\rangle)$", pad=0.02)
        ax0.axvline(cen, color=_C_LORENTZ, ls="--", lw=1.6)
        ax0.set_ylabel("time (ns)")
        ax0.set_title(rf"$|\eta|$ = {ch['eta']:.3f}   "
                      rf"({ch['window_ns']:.0f} ns window)", fontsize=10)

        # -- where the population that ISN'T P10 actually is ---------------------
        if "P_leak" in ch:
            meshL = axL.pcolormesh(off, np.asarray(ch["times_ns"], dtype=float),
                                   np.asarray(ch["P_leak"], dtype=float).T,
                                   shading="auto", cmap=leak_cmap, vmin=0.0, vmax=1.0)
            fig.colorbar(meshL, ax=axL, label=r"$P_{leak}$", pad=0.02)
        axL.axvline(cen, color=_C_LORENTZ, ls="--", lw=1.6)
        lb = ch.get("leak_breakdown", {})
        leak_row = leakage[i] if i < leakage.size else float("nan")
        axL.set_title(rf"leak {leak_row:.2f} at centre "
                      rf"(coupler {lb.get('coupler', float('nan')):.2f}, "
                      rf"$|f\rangle$ {lb.get('f_a', 0.0) + lb.get('f_b', 0.0):.2f}, "
                      rf"$|11\rangle$ {lb.get('double', float('nan')):.2f})", fontsize=8)

        # -- the oscillation itself, on resonance and one linewidth away ---------
        if "P10" in ch:
            P = np.asarray(ch["P10"], dtype=float)
            P01 = np.asarray(ch.get("P01", np.full_like(P, np.nan)), dtype=float)
            P_leak_full = np.asarray(ch.get("P_leak", np.full_like(P, np.nan)), dtype=float)
            ts = np.asarray(ch["times_ns"], dtype=float)
            hw = ch["fit"].get("hwhm_GHz", np.nan) * 1e3
            j_on = int(np.argmin(np.abs(off - cen)))
            axt.plot(ts, P[j_on], "-", lw=2.0, color=_C_LORENTZ,
                     label=rf"on resonance ({off[j_on]:+.2f} MHz)")
            axt.plot(ts, P01[j_on], "-", lw=1.4, color=_C_INK, alpha=0.6,
                     label=r"$P(|01\rangle)$")
            axt.plot(ts, P_leak_full[j_on], "--", lw=1.4, color=_C_LEAK,
                     label=r"$P_{leak}$")
            if np.isfinite(hw):
                j_off = int(np.argmin(np.abs(off - (cen + hw))))
                if j_off != j_on:
                    axt.plot(ts, P[j_off], "-", lw=1.6, color=_C_VERTEX, alpha=0.85,
                             label=rf"+1 HWHM ({off[j_off]:+.2f} MHz)")
            axt.axhline(1.0, color=_C_INK, ls=":", lw=1.0)
            axt.set_ylim(-0.03, 1.22)      # headroom so the legend clears the trace
            axt.set_ylabel(r"$P(|10\rangle)$")
            axt.set_title(rf"Rabi oscillation, peak {P[j_on].max():.3f}", fontsize=9)
            axt.legend(fontsize=6.5, framealpha=0.95, loc="upper right",
                       ncol=2, borderaxespad=0.3)
            axt.grid(alpha=0.25)

        ax1.plot(off, m, "o", ms=4.5, color=_C_INK, label="max-over-time $P(|10\\rangle)$")
        if np.any(np.isfinite(leak_env)):
            ax1.plot(off, leak_env, "--", lw=1.4, color=_C_LEAK, label=r"leak at metric")
        f = ch["fit"]
        if np.isfinite(f.get("hwhm_GHz", np.nan)) and f.get("ok"):
            xs = np.linspace(off.min(), off.max(), 400)
            w, d, b = f["hwhm_GHz"] * 1e3, f["depth"], f.get("base", 0.0)
            ax1.plot(xs, d * w ** 2 / (w ** 2 + (xs - cen) ** 2) + b,
                     "-", lw=2.0, color=_C_LORENTZ,
                     label=rf"Lorentzian, HWHM {w:.1f} MHz")
        ax1.axvline(cen, color=_C_LORENTZ, ls="--", lw=1.6,
                    label=f"centre {cen:+.2f} MHz")
        ax1.axvline(vtx, color=_C_VERTEX, ls=":", lw=1.8,
                    label=f"parabolic vertex {vtx:+.2f} MHz")
        gap = abs(cen - vtx)
        q = ch.get("quality", {})
        note = (f"contrast {np.nanmax(m) - np.nanmin(m):.2f}   estimators differ "
               f"{gap:.2f} MHz   leak {leakage[i] if i < leakage.size else float('nan'):.2f}"
               f"   quality {q.get('weight', float('nan')):.2f}")
        if dropped:
            note += f"   DROPPED ({dropped})"
        ax1.set_title(note, fontsize=8.5,
                      color=("#b3261e" if dropped else _C_INK))
        ax1.legend(fontsize=6.5, framealpha=0.95, loc="upper left",
                   borderaxespad=0.4)
        ax1.grid(alpha=0.25)
        if i == n - 1:
            for ax in (ax0, axL, ax1):
                ax.set_xlabel(r"pump offset from $|\omega_b-\omega_a|$ (MHz)")
            axt.set_xlabel("time (ns)")

    # -- the result: resonance vs drive (left) and leakage vs drive (right) -----
    axr = fig.add_subplot(gs[n, :2])
    axLr = fig.add_subplot(gs[n, 2:])
    ok = np.isfinite(ridge)
    axr.plot(eta[ok], ridge[ok], "o", ms=7, color=_C_LORENTZ, label="located resonance")
    if (~ok).any():
        reasons = sorted({ch.get("dropped") for ch in chevrons if ch.get("dropped")})
        axr.plot(eta[~ok], np.zeros((~ok).sum()), "x", ms=9, color=_C_VERTEX,
                 label=f"dropped ({', '.join(reasons)})" if reasons else "dropped")
    axr.set_xlabel(r"drive strength $|\eta|$")
    axr.set_ylabel("resonance offset (MHz)")
    axr.set_title("the shift curve the chirp is built from", fontsize=10)
    axr.legend(fontsize=8, framealpha=0.9)
    axr.grid(alpha=0.25)

    axLr.plot(eta, leakage, "o-", ms=7, lw=1.4, color=_C_LEAK, label="leak at resonance")
    axLr.set_title("leakage vs drive", fontsize=10)
    axLr.axvline(float(table["target_eta"]), color=_C_INK, ls=":", lw=1.4,
                label=f"target_eta={float(table['target_eta']):.2f}")
    axLr.set_xlabel(r"drive strength $|\eta|$")
    axLr.set_ylabel(r"$P_{leak}$ at the located resonance")
    axLr.set_ylim(-0.03, 1.03)
    axLr.legend(fontsize=8, framealpha=0.9)
    axLr.grid(alpha=0.25)

    fig.suptitle(title or (rf"Rabi sweep: resonance vs drive, "
                           rf"$\eta^*$ = {table['target_eta']:.2f}"), fontsize=12)
    return _savefig(fig, out)


def _cell_edges(centers: np.ndarray) -> np.ndarray:
    """Quad edges bracketing `centers`, for a `pcolormesh` with `shading="flat"`.

    Midpoints inside, half a step beyond each end; the ridge map stacks rows on
    DIFFERENT offset grids one quad row at a time. A single point gets a unit cell.
    """
    c = np.asarray(centers, dtype=float)
    if c.size == 0:
        return np.zeros(0, dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid,
                           [c[-1] + (c[-1] - mid[-1])]])


def plot_chirp_ridge(table: Dict[str, Any], proj: Dict[str, Any], wp_offset_GHz: float,
                     t_g: float, out: str = "figs/chirp_ridge.png",
                     title: Optional[str] = None,
                     shape: Optional[str] = None,
                     shape_kw: Optional[Dict[str, Any]] = None,
                     ridge_law: Optional[Dict[str, Any]] = None) -> str:
    """Overlay the chirp's pump trajectory on the Rabi map itself, not just its fit.

    `shape`/`shape_kw` (``shape_config(config)``) map time to drive along the pulse
    actually played; omitted, a raised cosine is assumed, which misplaces the chirp
    vertically on any other envelope. `ridge_law` (``stages.ridge_law``) supplies the
    ridge the chirp was built from, including rows the tracker recovered (drawn red);
    a replayed table carries no ``delta_MHz`` of its own.

    Qiu et al. 2023 (arXiv:2306.10162) Fig. 4b: pump frequency on x, drive on y, the
    Rabi metric as colour, with the chirp's instantaneous frequency riding the
    Stark-shifted ridge and a flat carrier at the same mean offset for contrast.

    NO INTERPOLATION: each row is drawn at its own measured offsets, so per-row
    adaptive spans render fine; resolution comes from more ``amp_points``/
    ``wp_points``. A table with no fitted law (a failed column) still draws, and
    rejected rows are marked. Past `measured_eta_max` (horizontal line) the ridge is
    extrapolated. This is a DEFINITIONAL self-consistency check; the independent one
    is the shaped-chevron residual in `run_tune_up` or ``chirp_ablation``.

    Returns the path written.
    """
    from snail_solver.envelope import Chirp, RaisedCosine
    plt = _pyplot()

    chevrons = list(table.get("chevrons", []))
    if not chevrons:
        raise ValueError("no chevrons to plot")
    eta = np.asarray(table["eta"], dtype=float)
    ridge = np.asarray(table.get("delta_MHz", np.full(eta.shape, np.nan)),
                       dtype=float)
    status = None
    if ridge_law is not None and ridge_law.get("ridge_MHz") is not None:
        eta = np.asarray(ridge_law["ridge_eta"], dtype=float)
        ridge = np.asarray(ridge_law["ridge_MHz"], dtype=float)
        status = list(ridge_law.get("ridge_status") or [])
    target_eta = float(proj["target_eta"])
    measured_eta_max = float(proj.get("measured_eta_max", np.nanmax(eta)))

    row_eta = np.array([float(c["eta"]) for c in chevrons])
    row_off = [np.asarray(c["offsets_GHz"], dtype=float) * 1e3 for c in chevrons]
    row_met = [np.asarray(c["metric"], dtype=float) for c in chevrons]
    dropped = [c.get("dropped") for c in chevrons]
    if status is not None and len(status) == len(chevrons):
        dropped = [None if st in ("gated", "tracked") else st for st in status]

    ts = np.linspace(0.0, float(t_g), 400)
    if shape is not None:
        _env = _shape_envelope(shape, shape_kw, float(t_g))
        _env.amp = target_eta
        eta_t = np.abs(np.asarray(_env.value_at(ts, np), dtype=complex))
    else:
        eta_t = np.asarray(RaisedCosine(target_eta, float(t_g)).value_at(ts))
    chirp_MHz = 1e3 * (float(wp_offset_GHz)
                       + np.asarray(Chirp(proj["coeffs_GHz"], float(t_g)).detuning(ts))
                       / TWO_PI)
    flat_MHz = np.full_like(ts, 1e3 * float(wp_offset_GHz))

    fig, ax = plt.subplots(figsize=(7.2, 5.2), layout="constrained")
    # One quad row per measured row on its OWN offset axis (edges, not centres).
    y_edges = _cell_edges(row_eta)
    mesh = None
    for i, (off, met) in enumerate(zip(row_off, row_met)):
        mesh = ax.pcolormesh(_cell_edges(off), y_edges[i:i + 2],
                            met[None, :], shading="flat", cmap="viridis",
                            vmin=0.0, vmax=1.0)
    fig.colorbar(mesh, ax=ax, label=r"$P(|10\rangle)$ (max over time)", pad=0.02)

    ys = np.linspace(float(row_eta.min()), float(max(row_eta.max(), target_eta)) * 1.02,
                     300)
    if target_eta > measured_eta_max:
        ax.axhline(measured_eta_max, color=_C_VERTEX, ls=":", lw=1.6,
                  label=f"measured up to |eta|={measured_eta_max:.2f}")
    if ridge_law is not None and ridge_law.get("nodes_eta") is not None:
        from snail_solver.ridge_chirp import shift_MHz
        ax.plot(float(ridge_law.get("delta0", 0.0)) + shift_MHz(ridge_law, ys), ys,
                "-", lw=1.4, color="white", alpha=0.85, label="ridge law")
    _trk = (np.array([st == "tracked" for st in status]) if status is not None
            and len(status) == len(ridge) else np.zeros(ridge.shape, bool))
    ax.plot(ridge[~_trk], eta[~_trk], "o", ms=6, color="white", mec=_C_INK, mew=1.0,
           label="measured ridge")
    if _trk.any():
        ax.plot(ridge[_trk], eta[_trk], "o", ms=6, color="#e34948", mec=_C_INK,
               mew=1.0, label="ridge, tracked through a rejected row")
    drop_eta = [e for e, d in zip(row_eta, dropped) if d]
    if drop_eta:
        ax.plot([0.0] * len(drop_eta), drop_eta, "x", ms=7, mew=1.6,
               color=_C_VERTEX, transform=ax.get_yaxis_transform(),
               clip_on=False,
               label=f"dropped ({', '.join(sorted({str(d) for d in dropped if d}))})")
    ax.plot(chirp_MHz, eta_t, "-", lw=2.6, color=_C_LORENTZ,
           label="chirped pump (rides the ridge)")
    ax.plot(flat_MHz, eta_t, "--", lw=2.0, color=_C_VERTEX,
           label="flat carrier (same mean offset)")
    ax.set_ylim(y_edges.min(), ys.max())
    ax.set_xlim(min(o.min() for o in row_off), max(o.max() for o in row_off))
    ax.set_ylabel(r"drive strength $|\eta|$ (the amplitude/voltage axis)")
    ax.set_xlabel("pump frequency offset (MHz)")
    ax.set_title(title or (rf"Rabi map with the chirp riding the ridge, "
                          rf"$\eta^*$ = {target_eta:.2f}"), fontsize=11)
    ax.legend(fontsize=7.5, framealpha=0.9, loc="best")
    return _savefig(fig, out)


def plot_eta_vs_ns(result: Dict[str, Any], out: str = "figs/eta_vs_ns.png",
                   title: Optional[str] = None) -> str:
    """Render :func:`verify_eta_matches_ns`; returns the path written.

    Top row: measured ``sqrt(<n_s(t)>)`` against the nominal ``|eta(t)|`` per drive.
    Bottom: ``sqrt(max n_s)`` vs nominal ``eta`` with a ``y = x`` reference; a
    departure that GROWS with drive means the eta axis is mislabelled there.
    """
    from snail_solver.envelope import RaisedCosine
    plt = _pyplot()

    rows = result["rows"]
    n = len(rows)
    fig = plt.figure(figsize=(3.4 * n, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, n, height_ratios=[1.0, 1.3])

    for i, row in enumerate(rows):
        ax = fig.add_subplot(gs[0, i])
        ts = np.asarray(row["times_ns"], dtype=float)
        ax.plot(ts, np.sqrt(np.clip(row["n_s_t"], 0.0, None)), "-", lw=2.0,
               color=_C_LORENTZ, label=r"measured $\sqrt{\langle n_s(t)\rangle}$")
        if result["shape"] == "raised_cosine":
            env = np.asarray(RaisedCosine(row["eta_nominal"], row["t_g_ns"]).value_at(ts))
        else:
            env = np.full_like(ts, row["eta_nominal"])
        ax.plot(ts, env, "--", lw=1.6, color=_C_INK, label=r"nominal $|\eta(t)|$")
        ax.set_title(rf"$\eta_{{nom}}$ = {row['eta_nominal']:.3f}", fontsize=9)
        ax.set_xlabel("time (ns)")
        ax.grid(alpha=0.25)
        if i == 0:
            ax.set_ylabel(r"$|\eta|$")
            ax.legend(fontsize=7, framealpha=0.9, loc="upper right")

    axr = fig.add_subplot(gs[1, :])
    eta_nom = np.asarray(result["eta_nominal"], dtype=float)
    sqrt_ns = np.asarray(result["sqrt_ns_peak"], dtype=float)
    axr.plot(eta_nom, sqrt_ns, "o-", ms=8, lw=1.4, color=_C_LORENTZ,
             label=r"measured $\sqrt{\max_t\langle n_s(t)\rangle}$")
    hi = float(max(np.nanmax(eta_nom), np.nanmax(sqrt_ns)) * 1.08)
    axr.plot([0.0, hi], [0.0, hi], "--", lw=1.6, color=_C_INK,
             label=r"$y=x$ (label matches $n_s$)")
    axr.axvline(result["target_eta"], color=_C_VERTEX, ls=":", lw=1.6,
                label=f"target_eta={result['target_eta']:.2f}")
    axr.set_xlabel(r"nominal $\eta$ (what the pulse was built to have)")
    axr.set_ylabel(r"measured $\sqrt{\langle n_s\rangle}$ (coupler occupation)")
    axr.set_title("does eta still mean sqrt(n_s)?", fontsize=11)
    axr.legend(fontsize=8, framealpha=0.9)
    axr.grid(alpha=0.25)

    fig.suptitle(title or f"eta vs sqrt(n_s), shape={result['shape']}", fontsize=12)
    return _savefig(fig, out)


def plot_post_chirp_table(post: Dict[str, Any], out: str = "figs/post_chirp_chevrons.png",
                          title: Optional[str] = None,
                          rabi_table: Optional[Dict[str, Any]] = None) -> str:
    """Render :func:`post_chirp_table`: does the calibrated chirp actually help?

    Per drive row: chirped raster; flat raster (same scale, A/B); envelopes with
    leakage; time trace at ``wp_offset``. Bottom band: transfer, leakage and
    resonance residual vs ``|eta|`` (residual ~0 where the chirp is valid), with the
    measured Rabi ridge overlaid if `rabi_table` is given. Returns the path.
    """
    plt = _pyplot()

    rows = list(post.get("rows", []))
    if not rows:
        raise ValueError("no rows to plot")
    eta = np.asarray(post["eta"], dtype=float)
    compare_flat = bool(post.get("compare_flat", False))
    n = len(rows)
    wp_MHz = float(post["record"]["wp_offset_GHz"]) * 1e3

    ncols = 4 if compare_flat else 3
    fig = plt.figure(figsize=(5.2 * ncols, 2.9 * n + 3.4), layout="constrained")
    gs = fig.add_gridspec(n + 1, ncols, height_ratios=[2.9] * n + [3.4])
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(ncols)]
                     for r in range(n)])

    for i, row in enumerate(rows):
        off = np.asarray(row["offsets_GHz"], dtype=float) * 1e3
        chirped, flat = row["chirped"], row.get("flat")
        show_flat = compare_flat and flat is not None
        col = 0
        ax_c = axes[i, col]; col += 1
        mesh = ax_c.pcolormesh(off, np.arange(chirped["P10"].shape[1]),
                               np.asarray(chirped["P10"], dtype=float).T,
                               shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        fig.colorbar(mesh, ax=ax_c, label=r"$P(|10\rangle)$ (chirped)", pad=0.02)
        ax_c.axvline(wp_MHz, color=_C_LORENTZ,
                    ls="--", lw=1.6)
        ax_c.set_title(rf"$|\eta|$ = {row['eta']:.3f}  chirped", fontsize=9)
        ax_c.set_ylabel("time index")

        if show_flat:
            ax_f = axes[i, col]; col += 1
            meshf = ax_f.pcolormesh(off, np.arange(flat["P10"].shape[1]),
                                    np.asarray(flat["P10"], dtype=float).T,
                                    shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            fig.colorbar(meshf, ax=ax_f, label=r"$P(|10\rangle)$ (flat)", pad=0.02)
            ax_f.axvline(wp_MHz, color=_C_VERTEX,
                        ls="--", lw=1.6)
            ax_f.set_title(rf"$|\eta|$ = {row['eta']:.3f}  flat carrier", fontsize=9)

        ax_e = axes[i, col]; col += 1
        ax_e.plot(off, chirped["metric"], "-", lw=2.0, color=_C_LORENTZ,
                 label="chirped")
        ax_e.plot(off, chirped["leak_at_metric"], "--", lw=1.2, color=_C_LEAK, alpha=0.8,
                 label="leak (chirped)")
        if show_flat:
            ax_e.plot(off, flat["metric"], "-", lw=1.6, color=_C_VERTEX, label="flat")
            ax_e.plot(off, flat["leak_at_metric"], ":", lw=1.2, color=_C_LEAK, alpha=0.5,
                     label="leak (flat)")
        ax_e.axvline(wp_MHz, color=_C_INK,
                    ls=":", lw=1.4, label="wp_offset")
        ax_e.set_ylim(-0.03, 1.05)
        ax_e.set_title(rf"P($t_g$) at wp_offset: {chirped['transfer_at_wp_offset']:.3f}"
                       + (rf" vs {flat['transfer_at_wp_offset']:.3f}"
                          if show_flat else ""), fontsize=8.5)
        ax_e.legend(fontsize=6.5, framealpha=0.9, loc="upper left")
        ax_e.grid(alpha=0.25)

        ax_t = axes[i, col]
        j_wp = int(np.argmin(np.abs(off - wp_MHz)))
        ax_t.plot(np.asarray(chirped["P10"])[j_wp], "-", lw=2.0, color=_C_LORENTZ,
                 label="chirped")
        ax_t.plot(np.asarray(chirped["P_leak"])[j_wp], "--", lw=1.2, color=_C_LEAK,
                 alpha=0.8, label="leak (chirped)")
        if show_flat:
            ax_t.plot(np.asarray(flat["P10"])[j_wp], "-", lw=1.6, color=_C_VERTEX,
                     label="flat")
            ax_t.plot(np.asarray(flat["P_leak"])[j_wp], ":", lw=1.2, color=_C_LEAK,
                     alpha=0.5, label="leak (flat)")
        ax_t.set_ylim(-0.03, 1.05)
        ax_t.set_title("time trace at wp_offset", fontsize=8.5)
        ax_t.legend(fontsize=6.5, framealpha=0.9, loc="upper left")
        ax_t.grid(alpha=0.25)
        if i == n - 1:
            ax_c.set_xlabel(r"pump offset from $\omega_b-\omega_a$ (MHz)")
            if show_flat:
                axes[i, 1].set_xlabel(r"pump offset from $\omega_b-\omega_a$ (MHz)")
            ax_e.set_xlabel(r"pump offset (MHz)")
            ax_t.set_xlabel("time index")

    # -- the money plots: transfer / leakage / residual vs drive -----------------
    gsb = gs[n, :].subgridspec(1, 3)
    ax_tr = fig.add_subplot(gsb[0, 0])
    ax_lk = fig.add_subplot(gsb[0, 1])
    ax_rs = fig.add_subplot(gsb[0, 2])

    transfer_chirped = np.asarray(post["transfer_chirped"], dtype=float)
    transfer_flat = np.asarray(post["transfer_flat"], dtype=float)
    leak_chirped = np.asarray(post["leak_chirped"], dtype=float)
    leak_flat = np.asarray(post["leak_flat"], dtype=float)
    residual_MHz = np.asarray(post["residual_MHz"], dtype=float)
    target_eta = float(post["record"]["target_eta"])

    ax_tr.plot(eta, transfer_chirped, "o-", ms=6, lw=1.4, color=_C_LORENTZ,
              label="chirped")
    if compare_flat:
        ax_tr.plot(eta, transfer_flat, "s--", ms=5, lw=1.4, color=_C_VERTEX,
                  label="flat carrier")
    ax_tr.axvline(target_eta, color=_C_INK, ls=":", lw=1.4)
    ax_tr.set_xlabel(r"drive strength $|\eta|$")
    ax_tr.set_ylabel(r"$P(|10\rangle)$ at wp_offset")
    ax_tr.set_title("does the chirp help?", fontsize=10)
    ax_tr.legend(fontsize=8, framealpha=0.9)
    ax_tr.grid(alpha=0.25)

    ax_lk.plot(eta, leak_chirped, "o-", ms=6, lw=1.4, color=_C_LEAK, label="chirped")
    if compare_flat:
        ax_lk.plot(eta, leak_flat, "s--", ms=5, lw=1.4, color=_C_INK, alpha=0.7,
                  label="flat carrier")
    ax_lk.axvline(target_eta, color=_C_INK, ls=":", lw=1.4)
    ax_lk.set_xlabel(r"drive strength $|\eta|$")
    ax_lk.set_ylabel(r"$P_{leak}$ at wp_offset")
    ax_lk.set_title("leakage vs drive", fontsize=10)
    ax_lk.legend(fontsize=8, framealpha=0.9)
    ax_lk.grid(alpha=0.25)

    ax_rs.plot(eta, residual_MHz, "o-", ms=6, lw=1.4, color=_C_LORENTZ,
              label="chirped residual")
    if rabi_table is not None:
        rt_eta = np.asarray(rabi_table["eta"], dtype=float)
        rt_ridge = np.asarray(rabi_table["delta_MHz"], dtype=float)
        ok = np.isfinite(rt_ridge)
        ax_rs.plot(rt_eta[ok], rt_ridge[ok], "x--", ms=6, lw=1.0, color=_C_INK,
                  alpha=0.7, label="Rabi ridge")
    ax_rs.axhline(0.0, color=_C_INK, ls=":", lw=1.2)
    ax_rs.axvline(target_eta, color=_C_INK, ls=":", lw=1.4)
    ax_rs.set_xlabel(r"drive strength $|\eta|$")
    ax_rs.set_ylabel("located resonance - wp_offset (MHz)")
    ax_rs.set_title("chirp residual vs drive", fontsize=10)
    ax_rs.legend(fontsize=8, framealpha=0.9)
    ax_rs.grid(alpha=0.25)

    fig.suptitle(title or (rf"Post-chirp validation, "
                           rf"$\eta^*$ = {target_eta:.2f}"), fontsize=12)
    return _savefig(fig, out)
