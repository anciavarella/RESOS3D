"""The connected correlator of two deuterons with S = 2 from the propagation of the product of four annihilation operators.

    python scripts/measure_dd.py A_FM N_R L_MAX [--dt DT] [--delta D ...] [--cut rotation step] [--both] [--exact] [--t-max T] [--eps EPS]

The operator is propagated with the fast engine in the basis {1, c, c^dag, c^dag c} with the cutoff delta (rlm3d/dd_propagation.py), with the
coupling C(L, r_n) and omega = 0. The rows are appended to data/explore_dd_propagation.csv, and items that are in the file are skipped. The correlators are divided
by the value at t = 0. These sizes test the propagation and not the scattering of two deuterons.

cut           rotation: the cutoff is applied after every rotation. step: it is applied after every Trotter step.
disc          exact: the disconnected correlator is computed from separate evolutions of two operators c c without a cutoff. same: it is propagated in the space of four
              nucleons with the same cutoff (--both).
kept          largest number of nonzero coefficients divided by the number without a cutoff. mean_kept is the average over the steps.
weight        sum of the removed squared coefficients divided by the norm of the source
conn          largest connected correlator without a cutoff, and err is the largest error from the cutoff at equal dt
conn_E, err_E the same for the magnitude of the Fourier transform at the energy E (MeV) above the threshold of two deuterons, with the evolution time T and eps
err_dt, err_dt_E    error from dt of the connected correlator without a cutoff, relative to the evolution that is continuous in time (--exact), otherwise empty
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.dd_propagation import DeuteronPairs, pair_source, separate_pairs  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

ENERGIES = np.array([0.0, 4.0])


def transform(x, dt, eps):
    """int_0^T dt exp(i (E + i eps) t) x(t) with the trapezoidal rule."""
    t = np.arange(len(x))*dt
    w = np.full(len(x), dt)
    w[[0, -1]] /= 2
    return np.exp(np.outer(1j*(2*E_DEUTERON + ENERGIES) - eps, t)) @ (w*x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--delta", type=float, nargs="*", default=[1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5])
    ap.add_argument("--cut", nargs="+", default=["rotation", "step"])
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--k", type=float, default=0.2)
    ap.add_argument("--b", type=float, default=4.0)
    args = ap.parse_args()
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, k=args.k, b=args.b, eps=args.eps, T=args.t_max, dt=args.dt)
    out = ResultsFile(ROOT/"data/explore_dd_propagation.csv", [*head, "cut", "disc", "delta"])
    runs = [(cut, disc, x) for cut in args.cut for disc in ("exact", "same")[:1 + args.both] for x in args.delta]
    runs = [x for x in [("none", "exact", 0.0)] + runs if not out.has(dict(head, cut=x[0], disc=x[1], delta=x[2]))]
    if not runs:
        return
    p = Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    c = pair_couplings(replace(p, n_nucleons=3), E_DEUTERON)
    S, n = pair_source(p, c, args.k, args.b), round(args.t_max/args.dt)
    A = DeuteronPairs(p, c, S)
    norm, step = A.source @ A.source, A.step(args.dt)
    full, rows, _ = A.correlator(step, n)
    disc = separate_pairs(p, c, S, args.dt, n)
    conn = (full - disc)/norm
    size, size_E = np.abs(conn).max(), np.abs(transform(conn, args.dt, args.eps))
    if args.both and any(x[1] == "same" for x in runs):
        D = DeuteronPairs(p, c, S, True)
        step_D = D.step(args.dt)
    for cut, kind, delta in runs:
        start = time.perf_counter()
        row = dict(head, cut=cut, disc=kind, delta=delta, states=A.basis.dim, rotations=step.rotations)
        kept, err, dt_err = rows, 0*conn, [""]*(1 + len(ENERGIES))
        weight = 0.0
        if delta:
            x, kept, weight = A.correlator(step, n, delta, cut)
            err = (x - full)/norm
            if kind == "same":
                err = err - (D.correlator(step_D, n, delta, cut)[0] - disc)/norm
        elif args.exact:
            y, H, exact = A.source.astype(complex), A.hamiltonian(), [norm]
            for _ in range(n):
                y = evolve(H, y, args.dt)
                exact.append(A.source @ y)
            z = conn - (np.array(exact) - separate_pairs(p, c, S, args.dt, n, exact=True))/norm
            dt_err = [f"{v:.3e}" for v in (np.abs(z).max(), *np.abs(transform(z, args.dt, args.eps)))]
        err_E = np.abs(transform(err, args.dt, args.eps))
        row.update(nonzero=int(rows.max()), kept=round(kept.max()/rows.max(), 5), mean_kept=round(kept.mean()/rows.max(), 5), weight=f"{weight:.3e}",
                   conn=f"{size:.3e}", err=f"{np.abs(err).max():.3e}", err_dt=dt_err[0])
        for q, E in enumerate(ENERGIES):
            row.update({f"conn_{E:g}": f"{size_E[q]:.3e}", f"err_{E:g}": f"{err_E[q]:.3e}", f"err_dt_{E:g}": dt_err[1 + q]})
        row["run_time"] = round(time.perf_counter() - start, 1)
        out.append(row)
        print(args.n_r, args.l_max, args.dt, cut, kind, delta, "kept", row["kept"], "err/conn %.3f" % (np.abs(err).max()/size), "at E:", (err_E/size_E).round(4),
              "dt", dt_err, "conn", size.round(4), size_E, "s", row["run_time"], flush=True)


def evolve(H, y, t):
    """exp(-i H t) y with the Taylor series, which is accurate for a small norm of H t."""
    pieces = max(1, int(np.ceil(abs(H).sum(axis=1).max()*t/4)))
    for _ in range(pieces):
        term, k = y, 0
        while np.linalg.norm(term) > 1e-14*np.linalg.norm(y):
            k += 1
            term = (-1j*t/pieces/k)*(H @ term)
            y = y + term
    return y


if __name__ == "__main__":
    main()
