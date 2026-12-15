#!/usr/bin/env python
"""GPU leakage sweep on the transmon-quartic coupler with the SNAIL's g5 and g6 terms
(snail_solver.snail_poly_tq_coupler.SnailPolyTQCoupler):

    H = g3 Phi_S^3 + g4 Phi_S^4 + g5 Phi_S^5 + g6 Phi_S^6 + sum_i (alpha_i/12) Phi_i^4

Same jobs file, sharding, skip logic, pulse and output rows as scripts/leak_sweep_gpu.py. This
script imports that module and replaces only its ``prepare``; the module file is not modified
(running scans import it). The device file is the usual leak_sweep wrapper; its device block
must have "transmon_quartic": true and may carry "g5_GHz" / "g6_GHz" (default 0, which makes
it the plain TQ model with pad 2).

Written for the SNAIL flux operating-point maps (scripts/flux_op_sweep.sh), where every device is
one flux bias of a g_n table: coupler_freq_GHz, g3..g6 all taken from that row.

    .venv/bin/python scripts/leak_sweep_snail_gpu.py --jobs JOBS.json --shard 0/1 --batch 64
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leak_sweep_gpu as G          # noqa: E402  (main, run_batch; prepare replaced)


def prepare(device_path, wp, eta, levels, chirp=None):
    """leak_sweep_gpu.prepare with the coupler built as SnailPolyTQCoupler (g5, g6 added)."""
    import leak_sweep as L
    L.DEVICE = device_path
    from snail_solver.device_utils import build_coupler
    from snail_solver.snail_poly_tq_coupler import SnailPolyTQCoupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    dev, branch = L.device()
    tq = dev.get("transmon_quartic")
    if not tq:
        raise ValueError(f"{device_path}: this runner needs a transmon_quartic device")
    if chirp:
        raise NotImplementedError("chirp is not supported by this runner")
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels, chirp_coeffs_GHz=[])
    t_g = float(nominal_t_g(cfg, eta))
    cpl, w_p, pk = build_coupler(cfg, t_g, 1.0, 0.0, None, None, chirp_coeffs_GHz=[])
    opts = tq if isinstance(tq, dict) else {}
    cross = {tuple(int(x) for x in k.split(",")): v
             for k, v in (opts.get("cross_participations") or {}).items()}
    cpl = SnailPolyTQCoupler.from_zhou_poly(cpl, g5_GHz=float(dev.get("g5_GHz", 0.0)),
                                            g6_GHz=float(dev.get("g6_GHz", 0.0)),
                                            cross_participations=cross)
    lin = np.real(np.diag(sum(cpl.omega[m] * (cpl.ad_ops[m] @ cpl.a_ops[m])
                              for m in range(cpl.n_modes))))
    D = L.dressed_comp(cpl, cpl.static_hamiltonian())
    return dict(cpl=cpl, t_g=t_g, pk=float(pk), lin=lin, D=D, wp=wp)


if __name__ == "__main__":
    G.prepare = prepare          # leak_sweep_gpu.main looks it up as a module global
    G.main()
