"""Read a stored Rabi ridge back, and gate its rows, without re-measuring.

A column's cost is its Rabi sweep (``amp_points x wp_points`` chevron solves, most of
its wall time). Everything after it is pure numpy over arrays the run already wrote
under ``columns/<tag>/stages/rabi``, so a stored table can be replayed
(``subharmonic_gate_scan --replay-rabi``) and its rows re-gated
(:func:`gate_rows`, used by :mod:`snail_solver.ridge_chirp`).

Stored for every column, INCLUDING failed ones (a failed column attaches its partial
table to the exception and ``_write_run`` stores it anyway):

    stages/rabi/
      eta delta_MHz contrast quality leakage windows_ns spans_MHz
      chevrons/  i00000..i00040, each with
                   offsets_GHz metric times_ns P10 P01 P_leak leak_at_metric
                   fit/{center_GHz hwhm_GHz depth base rmse vertex_GHz ok}
                   quality/{contrast gap_frac nrmse secondary hwhm_frac leak
                            weight reject}
                   leak_breakdown/{f_a f_b coupler double spectator}
                 attrs: eta, window_ns, span_MHz, norm_defect_max, and
                        `dropped` only on a rejected row

Older tables also carry ``fit``, ``stability``, ``held`` and ``n_held`` from the
removed shift-law fit; the loaders drop them.

Two pitfalls a re-read must avoid:

* ``delta_MHz`` and ``quality`` in older tables are stored POST-HOLD. Re-derive the
  ridge from ``chevrons[i]["fit"]["center_GHz"]`` and a fresh gate.
* ``n_offsets`` is not stored; the rail check's ``step = spans / (n_offsets - 1)``
  needs ``len(chevrons[i]["offsets_GHz"])`` per row (the adaptive span varies it).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np



# --------------------------------------------------------------------------
# reading a stored column
# --------------------------------------------------------------------------

def load_column_rabi(path: str, tag: str) -> Dict[str, Any]:
    """One column's stored Rabi table, in the shape `rabi_shift_table` returns.

    :func:`h5_io.load_tree` reverses the whole encoding and reads only the addressed
    group, so this stays thin. ``stark_crossing_eta`` exists only on a column stored
    from a ``RabiFitError`` partial, ``delta_MHz``/``quality`` may be post-hold, and
    ``fit``/``stability``/``held``/``n_held`` are leftovers of the removed shift-law
    fit (see the module docstring). All are DROPPED.
    """
    from snail_solver.h5_io import load_tree, split_address

    file_path, _ = split_address(path)
    table = load_tree(file_path, group=f"columns/{tag}/stages/rabi")
    if not table.get("chevrons"):
        raise KeyError(f"{file_path}:/columns/{tag} has no chevrons to re-fit")
    for key in ("fit", "stability", "held", "n_held", "stark_crossing_eta",
                "delta_MHz", "quality"):
        table.pop(key, None)
    return table


def load_npz_rabi(path: str) -> Dict[str, Any]:
    """A Rabi table from the ``*_rabi.npz`` a column worker writes beside its cache.

    Inverts :func:`subharmonic_gate_scan.save_column_rabi` (flat keys like
    ``chevrons/00037/metric``) into the nested shape :func:`load_column_rabi`
    returns. Prefer it when present: the worker writes it before returning, so it
    survives a killed run and exists for cache-served columns the parent never stores.
    """
    with np.load(path, allow_pickle=False) as z:
        table: Dict[str, Any] = {}
        rows: Dict[int, Dict[str, Any]] = {}
        for k in list(z.keys()):
            v = z[k]
            val = v.item() if v.ndim == 0 else v
            if isinstance(val, bytes):
                val = val.decode()
            parts = k.split("/")
            if parts[0] == "chevrons" and len(parts) >= 3:
                node, parts = rows.setdefault(int(parts[1]), {}), parts[2:]
            else:
                node = table
            for seg in parts[:-1]:
                node = node.setdefault(seg, {})
            node[parts[-1]] = val
    table["chevrons"] = [rows[i] for i in sorted(rows)]
    for key in ("fit", "stability", "held", "n_held", "stark_crossing_eta",
                "delta_MHz", "quality"):
        table.pop(key, None)
    return table


def iter_columns(path: str) -> Iterator[Tuple[str, str, float]]:
    """``(tag, status, delta_GHz)`` for every column in a scan file.

    ``status`` is the group attribute `_write_run` stamps: ``"ok"`` or ``"failed"``.
    Both kinds carry their chevrons, so failed columns are re-analysable too.
    """
    import h5py

    from snail_solver.h5_io import split_address

    file_path, _ = split_address(path)
    with h5py.File(file_path, "r") as h:
        cols = h.get("columns")
        if cols is None:
            return
        for tag in cols:
            g = cols[tag]
            yield (str(tag), str(g.attrs.get("status", "?")),
                   float(g.attrs.get("delta_GHz", float("nan"))))


# --------------------------------------------------------------------------
# the row gate
# --------------------------------------------------------------------------

def narrow_slice(offsets_GHz: np.ndarray, n_narrow: int) -> slice:
    """The central `n_narrow` points -- a widened row's ORIGINAL grid.

    ``rabi_shift_table`` grows ``n_off`` by the same factor as the span, so a
    widened row is the original grid plus equal padding on each side at the same
    step; the "never widened" counterfactual is an exact re-read. Raises ValueError
    when the counts do not line up, rather than silently comparing different data.
    """
    n = len(offsets_GHz)
    if n_narrow > n or (n - n_narrow) % 2:
        raise ValueError(
            f"{n} offsets cannot be an even growth of {n_narrow}; this row was "
            f"not produced by the symmetric span growth the slice assumes")
    pad = (n - n_narrow) // 2
    return slice(pad, n - pad)


def gate_rows(chevrons: Sequence[Dict[str, Any]], *,
              wp_offset_GHz: float = 0.0,
              n_narrow: Optional[int] = None,
              refit_centers: bool = False,
              **quality_kw) -> Tuple[np.ndarray, np.ndarray, List[Optional[str]]]:
    """Re-run the per-row quality gate over stored chevrons.

    Returns ``(ridge_MHz, weights, rejects)`` with ``nan`` in the ridge for rejected
    rows (as `rabi_shift_table` does). By default `chevron_quality` is applied to each
    row's STORED Lorentzian fit, so the original thresholds reproduce the recorded
    ridge; ``refit_centers=True`` re-runs `fit_chevron_center` too. `n_narrow` emulates
    a run without the ``_too_wide`` span growth by cropping each row to its original
    central grid (and span) before fitting and gating.
    """
    from snail_solver.tune_up import chevron_quality, fit_chevron_center

    n = len(chevrons)
    ridge = np.full(n, np.nan, dtype=float)
    weights = np.zeros(n, dtype=float)
    rejects: List[Optional[str]] = [None] * n

    for i, ch in enumerate(chevrons):
        off = np.asarray(ch["offsets_GHz"], dtype=float)
        met = np.asarray(ch["metric"], dtype=float)
        span = float(ch.get("span_MHz", np.nan))
        if n_narrow is not None and len(off) > n_narrow:
            sl = narrow_slice(off, n_narrow)
            # the span shrinks with the grid; the gate compares hwhm against it
            span *= (n_narrow - 1) / (len(off) - 1)
            off, met = off[sl], met[sl]
            cen = fit_chevron_center(off, met)
        elif refit_centers:
            cen = fit_chevron_center(off, met)
        else:
            cen = dict(ch.get("fit") or {})

        leak = (ch.get("quality") or {}).get("leak")
        q = chevron_quality(cen, off, met, span,
                            leak=(None if leak is None else float(leak)),
                            **quality_kw)
        rejects[i] = q["reject"]
        weights[i] = float(q["weight"])
        if q["reject"]:
            continue
        ridge[i] = (float(cen["center_GHz"]) - float(wp_offset_GHz)) * 1e3
    return ridge, weights, rejects
