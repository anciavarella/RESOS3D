"""Response from the diagonalization of H in the space of the states O |Psi> for all operators O of rank 1 or 2, as the reference of the best closure for these operators (Part B of TRUNCATION_PLAN.md).

    python scripts/measure_closure.py NX NY NZ A [--ranks RANK ...] [--states STATE ...] [--cache DIR]

This is the projection with the metric of the nucleus. It is not a method of the project and is computed only in the small boxes, where it shows how much of the error of a truncation is caused by the closure and not by
the set of operators. The states are the exact vectors of rlm3d/exact_box.py, so that the densities of three and four nucleons enter without being computed. Rows are appended to data/explore_truncation.csv with
the technique closure:RANK. No last time is used, so that error and error_best are equal and T is empty. strength is the part of the norm of Theta^dag |Psi> in the space, which is 1, and coefficients is the dimension of the
space. The rank 2 is possible for 4 nucleons and for 8 nucleons on 8 sites.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_truncation import AVERAGES, FILE, KEYS, W, Case  # noqa: E402
from rlm3d.alpha_cubic import averaged_response  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402


def closure(case, s, rank, cut=1e-9):
    """Energies above that of the state and strengths of Theta^dag |Psi> in the space of the operators up to the rank, with its dimension."""
    X, psi, N, D = case.X, s["psi"], case.box.N, case.X.D
    keep, weight = X.symmetric_part()
    root = np.sqrt(weight)
    position = np.zeros(D**4, np.int32)
    index = np.array(np.unravel_index(keep, (D,)*4))
    for p in ((0, 1, 2, 3), (1, 0, 2, 3), (2, 0, 1, 3), (3, 0, 1, 2)):
        for q in ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)):
            order = [p[0]] + [p[i] for i in q]
            position[np.ravel_multi_index(index[order], (D,)*4)] = np.arange(len(keep))
    reduce = lambda v: v.ravel()[keep]*root
    expand = lambda r: (r/root)[position].reshape((D,)*4)
    units = []
    for k in range(N):
        for m in range(N):
            a = np.zeros((N, N))
            a[k, m] = 1
            units.append(X.one_body(a).real)
    vectors, products = [], []
    for i, u in enumerate(units):
        v = X.act(u, psi)
        vectors.append(reduce(v))
        if rank == 2:
            products += [reduce(X.act(units[j], v)) for j in range(i, len(units))]
    vectors += products
    del products
    B = np.array(vectors)
    del vectors
    # an orthonormal basis of the space from the eigenvectors of the matrix of overlaps, followed by a second orthogonalization of the same kind, which requires less memory than a QR decomposition
    values, U = np.linalg.eigh(B @ B.T)
    use = values > cut*values.max()
    Q = (U[:, use]/np.sqrt(values[use])).T @ B
    del B
    values, U = np.linalg.eigh(Q @ Q.T)
    Q = (U/np.sqrt(values)).T @ Q
    H = np.array([Q @ reduce(X.apply(expand(v))) for v in Q])
    e, u = np.linalg.eigh((H + H.T)/2)
    c = Q @ (reduce(s["chi"].real) + 1j*reduce(s["chi"].imag))
    return e - s["energy"], np.abs(u.T @ c)**2, len(Q)


def run(args):
    out = ResultsFile(FILE, KEYS)
    base = dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1], q=" ".join(f"{x:g}" for x in args.q), dt=args.dt)
    todo = [(rank, state) for state in args.states for rank in args.ranks if not out.has(base | dict(technique=f"closure:{rank}", state=state, eps=AVERAGES[-1]))]
    if not todo:
        return
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    t = args.dt*np.arange(round(args.t_max/args.dt) + 1)
    exact = np.exp(-1j*np.outer(t, case.e)) @ case.w
    for rank, state in todo:
        start, s = time.time(), case.state(state)
        e, w, dim = closure(case, s, rank)
        late = np.flatnonzero(np.abs(np.exp(-1j*np.outer(t, e)) @ w - exact) > 0.05*case.w.sum())
        for eps in AVERAGES:
            S = averaged_response(case.e, case.w, W, eps)
            error = np.abs(averaged_response(e, w, W, eps) - S).max()/S.max()
            row = base | dict(technique=f"closure:{rank}", state=state, eps=eps, strength=f"{w.sum()/case.w.sum():.4f}", T="", estimate="", error=f"{error:.4f}", T_best="", error_best=f"{error:.4f}",
                              t05=round(float(t[max(late[0] - 1, 0)]), 4) if len(late) else "", E=round(case.E, 3), E_state=round(s["energy"], 3), overlap=round(s["overlap"], 4), growth=0.0, coefficients=dim, step="",
                              seconds=round(time.time() - start, 1))
            out.append(row)
            print(*(f"{k}={row[k]}" for k in ("technique", "state", "eps", "strength", "error", "t05", "coefficients", "seconds")), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("shape", type=int, nargs=3)
    ap.add_argument("A", type=int)
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
    ap.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1])
    ap.add_argument("--states", nargs="+", default=["exact"])
    ap.add_argument("--cache")
    run(ap.parse_args())
