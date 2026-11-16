"""
floquet_drag.py
===============

Recursive DRAG whose channels come from a PRECOMPUTED list of Floquet-tracked
resonances, not from the analytic collision audit.

The audited channels (``sweep_common._nearest_collision``, ``spectator_audit``) carry a
static beat ``Delta_0`` and at most a linear ``stark_scale`` x chirp; the processes that
actually leak (``docs/floquet-analysis.md``, ``results/floquet/floquet_peaks_2026-10-29``) are
Stark-swept by tens to hundreds of MHz over the pulse, so a static beat puts the DRAG
quadrature at the wrong detuning for most of the gate. Here each channel's beat follows
the drive through the Floquet-tracked dressed beat

    Delta_j(t) = 2 pi [ D_j(|eta(t)|) ] - n_pump delta(t),
    D_j(|eta|) = E_f - E_i - k w_p      (windowed diabatic quasienergies, floquet.track)

with ``D_j`` a polynomial fit in |eta| to the tracked beat, so the derivative jets the
recursive formula needs (``drag.apply_drag``) follow by jet composition with the
envelope's own jet: ``|eta(t)|`` is the BASE envelope (amplitude included; the tone is
``is_eta``), so ``D_j(|eta(t)|)`` and all its time derivatives are exact.

The list is a JSON file written by ``scripts/build_resonance_table.py`` from a finished
``floquet_peaks.py`` run: one record per (w_p, input, partner) with the beat on its
|eta| grid. :func:`load_table` reads it, :func:`channels_at` picks the eligible records at
one pump and turns them into :class:`FloquetDragChannel`, and :func:`attach` puts them on
a coupler built by ``device_utils.build_coupler`` (DRAG off) through
:class:`FloquetPumpTone`. Nothing is recomputed: a pump that is not in the list gets no
channels, and :func:`channels_at` says so.

Sign of the pump count. A process that absorbs k > 0 pump quanta is driven by
``eta^k`` (``beat = separation - k w_p``, the codebase convention). One that EMITS them
(k < 0) is driven by ``eta*^|k|``; conjugating Eq. (4) of Li et al. shows its
substitution is ``F^(|k|)`` with the beat negated. So a k < 0 record becomes a channel
with ``n_photon = n_pump = |k|`` and beat ``-D``.

Only processes the quadrature can treat are eligible: no zero crossing on the ramp
(the quadrature is singular there -- those want a chirp), the window keeps the states
(captured >= CAPTURE_MIN), the partner holds >= SHARE_MIN of the replayed leak, and
the polynomial reproduces the tracked beat to max(FIT_TOL_MHZ, FIT_REL min |beat|).
The fit is deliberately low order (FIT_DEG): the tracked beat carries 10-40 MHz steps
where the 150 MHz window re-centres, and the quadrature needs smooth derivatives of
Delta(t), not those steps. Its error enters the correction as resid/|Delta|, so the
relative bound caps that at FIT_REL.

This module only imports from the shared pipeline modules; it does not change them.
The batched ``jax_engine`` rebuilds channel detunings from its own frozen spec and does
NOT see the Floquet beat -- use the QuTiP path (``ZhouCoupler.to_qutip_hamiltonian``).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from snail_solver.envelope import DragChannel, PumpTone
from snail_solver.jet import Jet

TWO_PI = 2.0 * np.pi

SHARE_MIN = 0.1
CAPTURE_MIN = 0.5
FLOOR_MHZ = 2.0
FIT_DEG = 4
FIT_TOL_MHZ = 1.0
FIT_REL = 0.25
WP_TOL_GHZ = 5e-4


@dataclass(frozen=True)
class FloquetDragChannel(DragChannel):
    """A :class:`DragChannel` whose beat follows the drive.

    ``beat_GHz`` is the beat at zero drive; ``stark_poly_GHz`` = ``(c_1, c_2, ...)`` adds
    ``sum_j c_j |eta|^j`` (GHz), the Floquet-tracked Stark sweep. ``label`` names the
    record it came from (``"110->011 k=+3 @ 0.338 GHz"``).
    """

    stark_poly_GHz: Tuple[float, ...] = ()
    label: str = ""


def _poly_jet(coeffs: Sequence[float], x: Jet) -> Jet:
    """``sum_{j>=1} coeffs[j-1] x^j`` as a jet, by Horner's rule."""
    acc = Jet.constant(0.0 * x.value, x.order)
    for c in reversed(tuple(coeffs)):
        acc = acc.add(Jet.constant(float(c) + 0.0 * x.value, x.order)).mul(x)
    return acc


@dataclass
class FloquetPumpTone(PumpTone):
    """A :class:`PumpTone` that adds each :class:`FloquetDragChannel`'s Stark sweep,
    evaluated on the base envelope ``|eta(t)|``, to the parent's chirp-moved beat.
    Plain :class:`DragChannel` entries behave exactly as on the parent."""

    def _stark_jet(self, ch: DragChannel, t: Any, order: int, xp: Any) -> Optional[Jet]:
        coeffs = getattr(ch, "stark_poly_GHz", ())
        if not coeffs:
            return None
        eta = Jet.from_derivs(self.envelope.jet_at(t, order, xp))
        return _poly_jet([TWO_PI * c for c in coeffs], eta)

    def channel_detuning(self, ch: DragChannel, t: Any, xp: Any = np) -> Any:
        base = super().channel_detuning(ch, t, xp)
        s = self._stark_jet(ch, t, 0, xp)
        return base if s is None else base + s.value

    def channel_detuning_jet(self, ch: DragChannel, t: Any, order: int,
                             xp: Any = np) -> tuple:
        base = super().channel_detuning_jet(ch, t, order, xp)
        # the parent takes its value from self.channel_detuning, which already holds
        # the Stark term: restore the parent's own value before adding the jet
        base = (PumpTone.channel_detuning(self, ch, t, xp),) + tuple(base[1:])
        s = self._stark_jet(ch, t, order, xp)
        if s is None:
            return base
        return tuple(b + d for b, d in zip(base, s.derivs()))

    def channel_detuning_jets(self, channels: Sequence[DragChannel], t: Any,
                              order: int, xp: Any = np) -> list:
        out = []
        for c, base in zip(channels, super().channel_detuning_jets(channels, t, order, xp)):
            s = self._stark_jet(c, t, order, xp)
            out.append(base if s is None else tuple(b + d for b, d in zip(base, s.derivs())))
        return out


# ---------------------------------------------------------------------------
# the precomputed list
# ---------------------------------------------------------------------------
def load_table(path: str) -> Dict[str, Any]:
    """The resonance list written by ``scripts/build_resonance_table.py``."""
    with open(path) as f:
        return json.load(f)


def fit_beat(eta: Sequence[float], beat_MHz: Sequence[float],
             deg: int = FIT_DEG) -> Tuple[float, Tuple[float, ...], float]:
    """``(D0 GHz, (c_1..c_deg) GHz, max residual MHz)``: a least-squares polynomial in
    |eta| through the tracked beat, its constant term pinned to the zero-drive value."""
    x = np.asarray(eta, float)
    y = np.asarray(beat_MHz, float) * 1e-3
    d0 = float(y[0])
    A = np.stack([x ** j for j in range(1, deg + 1)], axis=1)
    c, *_ = np.linalg.lstsq(A, y - d0, rcond=None)
    resid = float(np.max(np.abs(A @ c + d0 - y))) * 1e3
    return d0, tuple(float(v) for v in c), resid


def eligible(rec: Dict[str, Any]) -> Tuple[bool, str]:
    """Whether a record can be a DRAG channel, and why not."""
    if rec["kind"] == "cross":
        return False, f"crosses zero at |eta| = {rec['eta_star']:.2f} (chirp, not DRAG)"
    if rec["min_abs_MHz"] < FLOOR_MHZ:
        return False, f"min |beat| {rec['min_abs_MHz']:.1f} MHz < {FLOOR_MHZ:g}"
    if rec["captured_min"] < CAPTURE_MIN:
        return False, f"window holds {rec['captured_min']:.2f} < {CAPTURE_MIN:g}"
    if rec["share"] < SHARE_MIN:
        return False, f"partner holds {rec['share']:.0%} of the leak < {SHARE_MIN:.0%}"
    if rec["k"] == 0:
        return False, "k = 0: static, no pump dependence"
    _d0, _c, resid = fit_beat(rec["eta_grid"], rec["beat_MHz"])
    tol = max(FIT_TOL_MHZ, FIT_REL * rec["min_abs_MHz"])
    if resid > tol:
        return False, f"polynomial misses the tracked beat by {resid:.1f} > {tol:.1f} MHz"
    return True, ""


def to_channel(rec: Dict[str, Any]) -> FloquetDragChannel:
    """One record as a channel (see the module notes for k < 0)."""
    d0, c, _ = fit_beat(rec["eta_grid"], rec["beat_MHz"])
    k = int(rec["k"])
    sgn = 1.0 if k > 0 else -1.0
    return FloquetDragChannel(
        beat_GHz=sgn * d0, n_pump=abs(k), n_photon=abs(k), quotient_rule=True,
        stark_poly_GHz=tuple(sgn * v for v in c),
        label=f"{rec['input']}->{rec['partner']} k={k:+d} @ {rec['w_p_GHz']:.3f} GHz")


def channels_at(table: Dict[str, Any], w_p_GHz: float, eta_peak: Optional[float] = None,
                inputs: Optional[Sequence[str]] = None,
                tol_GHz: float = WP_TOL_GHZ) -> Tuple[List[FloquetDragChannel], List[Tuple[str, str]]]:
    """Eligible channels for a pump at `w_p_GHz` from the precomputed list, and the
    ``(label, reason)`` of every record at that pump that was left out.

    A record's beat is known only on its own |eta| grid, so with `eta_peak` given a
    record whose grid ends below it is refused. Returns ``([], [])`` when the list has
    no record at this pump: nothing is computed here.
    """
    chans, skipped = [], []
    for rec in table["records"]:
        if abs(rec["w_p_GHz"] - float(w_p_GHz)) > tol_GHz:
            continue
        if inputs is not None and rec["input"] not in inputs:
            continue
        lab = f"{rec['input']}->{rec['partner']} k={rec['k']:+d}"
        if eta_peak is not None and rec["eta_grid"][-1] < float(eta_peak) - 1e-9:
            skipped.append((lab, f"grid ends at |eta| = {rec['eta_grid'][-1]:.2f}"))
            continue
        ok, why = eligible(rec)
        if ok:
            chans.append(to_channel(rec))
        else:
            skipped.append((lab, why))
    return chans, skipped


def attach(cpl, channels: Sequence[DragChannel]) -> FloquetPumpTone:
    """Replace the coupler's (DRAG-off) first tone by a :class:`FloquetPumpTone` with
    `channels`, keeping its already-normalized envelope, carrier, phase and chirp.
    Call before ``to_qutip_hamiltonian``. Raises like ``check_drag_detuning`` when a
    beat reaches zero mid-pulse."""
    from snail_solver.device_utils import check_drag_detuning
    old = cpl._pump_tones[0]
    if old.drag_channels_resolved():
        raise ValueError("attach() expects a coupler built with DRAG off")
    fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(PumpTone)}
    fields.update(drag=False, delta_drag_GHz=None,
                  drag_channels=list(channels) if channels else None)
    tone = FloquetPumpTone(**fields)
    if channels:
        check_drag_detuning(tone)
    cpl._pump_tones[0] = tone
    return tone
