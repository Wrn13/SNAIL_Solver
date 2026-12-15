"""Floquet branches at chosen detunings with every branch's population grouped by
transmon state (summed over coupler photons), for colouring branches by leak-MANIFOLD
weight instead of the weight on a single bare Fock state.

Same model, |eta| grid, steps and Hungarian tracking as floquet_branch_map.py /
floquet_branch_map_gpu.py. Each output npz (OUTDIR/q<Q>_levels<L>/levels<L>/d<delta>.npz)
holds that format's fields (eps_GHz, labels, eta, weights on WATCH, ...) plus
  Wab     (n_eta, dim, Q, Q)  population of every branch on transmon state |a b>,
                              summed over coupler photon number n_s
  W00n    (n_eta, dim, L)     population of every branch on |0 0 n_s>
  columns (4, n_eta, dim)     full population vector of the |000>/|100>/|010>/|110>
                              branches (column_keys), as in the q10 map
Branch m is labelled labels[m] (its |eta| = 0 Fock state).

Subcommands (run from the repo root):
  cpu    OUTDIR   propagators on the CPU (fine at 3 transmon levels, 108 states)
  props  OUTDIR   GPU: propagators for the |eta| chunk --eta-shard i/n of every detuning
                  -> OUTDIR/q<Q>_levels<L>/U/d<delta>.e<i>of<n>.npy (for large dims: one
                  detuning spread over several MIG slices)
  track  OUTDIR   propagators from U files in OUTDIR/q<Q>_levels<L>/U -- either one
                  d<delta>.npy per detuning (`floquet_branch_map_gpu.py props OUTDIR`) or the
                  --eta-parts n chunks written by `props` -- deleted once tracked

  --ref DIR  check the quasienergies against a stored map DIR/levels<L>/d<delta>.npz
"""
import argparse
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import floquet_branch_map as M  # noqa: E402
import floquet_branch_map_gpu as G  # noqa: E402


def chunks(n_eta, parts):
    return np.array_split(np.arange(n_eta), parts)


def u_files(root, d, parts):
    if parts <= 1:
        return [os.path.join(root, "U", f"d{d:+.0f}.npy")]
    return [os.path.join(root, "U", f"d{d:+.0f}.e{i}of{parts}.npy") for i in range(parts)]


def compute(d, q, L, etas, steps, root, from_u, parts=1):
    from snail_solver import floquet as F
    m = G.model(d, q, L)
    if tuple(m.dims) != (q, q, L):
        raise ValueError(f"unexpected dims {m.dims}")
    dim = int(np.prod(m.dims))
    files = u_files(root, d, parts)
    prop = None
    if from_u:
        Us = [np.load(u, mmap_mode="r") for u in files]
        where = {int(n): (j, k) for j, ch in enumerate(chunks(len(etas), len(files)))
                 for k, n in enumerate(ch)}
        if sum(len(x) for x in Us) != len(etas):
            raise ValueError("U parts do not cover the |eta| grid")
        prop = lambda n, _e: np.array(Us[where[n][0]][where[n][1]])  # noqa: E731
    every = [tuple(int(x) for x in np.unravel_index(i, m.dims)) for i in range(dim)]
    watch = G.WATCH if q > 3 else M.WATCH          # |3> states exist only above 3 levels
    tr = F.track(m, etas, n_steps=steps, weights_on=watch, diabatic_of=(),
                 propagator=prop, columns_of=every)
    keys = [F.key(o) for o in watch]
    # cols[n, m, i] = population of branch m on Fock state i
    cols = np.stack([tr["columns"][F.key(o)] for o in every], axis=1)
    del tr["columns"]
    c4 = cols.reshape(len(etas), dim, q, q, L)
    Wab = c4.sum(axis=4).astype(np.float32)
    W00n = c4[:, :, 0, 0, :].astype(np.float32)
    ckeys = [F.key(o) for o in G.COLUMNS]
    cidx = [every.index(tuple(o)) for o in G.COLUMNS]
    out = M.path_for(root, L, d)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp, delta_MHz=d, levels=L, qubit_levels=q, n_steps=steps, w_p_GHz=tr["w_p_GHz"],
        eta=tr["eta"], labels=np.array(tr["labels"]), watch=np.array(keys),
        eps_GHz=tr["eps_GHz"], own_weight=tr["own_weight"].astype(np.float32),
        step_overlap=tr["step_overlap"].astype(np.float32),
        weights=np.stack([tr["weights"][k] for k in keys]).astype(np.float32),
        Wab=Wab, W00n=W00n, column_keys=np.array(ckeys),
        columns=cols[:, cidx, :].transpose(1, 0, 2).astype(np.float32))
    os.replace(tmp, out)
    if from_u:
        del Us, prop
        for u in files:
            os.remove(u)
    return d, out


def props(a, root, etas):
    import jax
    i, n = (int(x) for x in a.eta_shard.split("/"))
    idx = chunks(len(etas), n)[i]
    os.makedirs(os.path.join(root, "U"), exist_ok=True)
    for d in M.parse_deltas(a.deltas):
        u = u_files(root, d, n)[i]
        if os.path.exists(M.path_for(root, a.levels, d)) or os.path.exists(u):
            continue
        t = time.time()
        U, K = G.gpu_propagators(G.model(d, a.qubit_levels, a.levels), etas[idx], a.steps,
                                 batch=a.batch, device=jax.devices()[0])
        np.save(u[:-4] + ".tmp.npy", U)
        os.replace(u[:-4] + ".tmp.npy", u)
        print(f"[props {a.eta_shard}] delta={d:+.0f} MHz |eta| {etas[idx[0]]:.4f}..{etas[idx[-1]]:.4f} "
              f"({len(idx)}) K={K} {time.time() - t:.0f}s", flush=True)


def check(ref, L, d, out):
    if not ref:
        return ""
    a = np.load(M.path_for(ref, L, d))["eps_GHz"]
    b = np.load(out)["eps_GHz"]
    return f"; max |eps - stored| = {np.abs(a - b).max() * 1e3:.3g} MHz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("cpu", "props", "track"))
    ap.add_argument("outdir")
    ap.add_argument("--qubit-levels", type=int, default=3)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--deltas", default="-240,-170,-70,200")
    ap.add_argument("--eta-max", type=float, default=1.5)
    ap.add_argument("--n-eta", type=int, default=201)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--eta-shard", default="0/1", help="props: this |eta| chunk i/n")
    ap.add_argument("--eta-parts", type=int, default=1, help="track: chunks per detuning")
    ap.add_argument("--batch", type=int, default=12)
    a = ap.parse_args()
    q, L = a.qubit_levels, a.levels
    root = G.sub(a.outdir, q, L)
    etas = np.linspace(0.0, a.eta_max, a.n_eta)
    if a.cmd == "props":
        props(a, root, etas)
        return
    todo = [d for d in M.parse_deltas(a.deltas) if not os.path.exists(M.path_for(root, L, d))]
    from_u = a.cmd == "track"
    print(f"{a.cmd}: {len(todo)} detunings -> {root}", flush=True)
    running = {}
    with ProcessPoolExecutor(max(1, len(todo))) as ex:
        while todo or running:
            for d in list(todo):
                if not from_u or all(map(os.path.exists, u_files(root, d, a.eta_parts))):
                    todo.remove(d)
                    running[ex.submit(compute, d, q, L, etas, a.steps, root, from_u,
                                      a.eta_parts)] = d
            if not running:
                time.sleep(30)
                continue
            done, _ = wait(list(running), timeout=30, return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f)
                d, out = f.result()
                print(f"delta {d:+.0f}: wrote {out}{check(a.ref, L, d, out)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
