"""The fast engine for the neutron and the deuteron in the quartet channel against the exact reference (Stage 13).

    python scripts/measure_nd.py A_FM N_R L_MAX [--dt DT ...] [--delta D ...] [--t-max T] [--omega W] [--steps N]

The full and the disconnected correlators of the interpolating operators of Stage 12 are propagated with the Trotter circuit, and
the amputated amplitude at the fixed momenta is obtained from them with the LSZ reduction. All errors refer to the exact
correlators in the same basis. The rows are appended to data/stage13_nd_engine.csv, and items that are in the file are
skipped. The first dt is computed for all delta and the other values only for delta = 0. The row with dt = "extrapolated" contains the
extrapolation in dt^2 from the two smallest values. These sizes test the propagation and not the phase shift.

err_corr      largest error of a correlator divided by the square root of the norms of the sources
err_T         largest error of an element of the amplitude relative to the largest element, for the evolution time T
err_T_time    the same for the exact correlators with the evolution time T, relative to an infinite time
delta         cutoff of the amplitudes relative to the norm of the source
weight_delta  sum of the removed squared amplitudes divided by the norm of the source, largest value of all sources
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.estimator import fourier  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import NeutronDeuteron  # noqa: E402
from rlm3d.nd_propagation import QuartetPropagation, exact_correlators  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.prop_numba import propagate  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

ENERGIES = np.array([-1.0, 0.5, 1.0])


def reduction(N, full, disc):
    """The amputated amplitude from the correlators at one energy, as in NeutronDeuteron.amplitude."""
    D, D_disc = N.contact + full, N.contact + disc
    P = np.linalg.solve(D_disc.T, N.norm.T).T
    T = P @ (D - D_disc) @ P.T
    return (T + T.T)/2


def amplitudes(N, times, full, disc, eps):
    """The amplitude at all energies from correlators with the index (source, time, sink)."""
    shift = E_DEUTERON + 1.5*N.p.omega
    G = [np.array([[fourier(times, x[i, :, j], ENERGIES, eps, shift) for j in range(len(x))] for i in range(len(x))])
         for x in (full, disc)]
    return np.array([reduction(N, G[0][..., e].T, G[1][..., e].T) for e in range(len(ENERGIES))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--dt", type=float, nargs="+", default=[0.02, 0.01])
    ap.add_argument("--delta", type=float, nargs="*", default=[])
    ap.add_argument("--t-max", type=float, default=6.0)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=args.omega, eps=args.eps, T=args.t_max)
    out = ResultsFile(ROOT/"data/stage13_nd_engine.csv", [*head, "dt", "delta"])
    runs = [(dt, 0.0) for dt in args.dt] + [(args.dt[0], x) for x in args.delta]
    runs = [x for x in runs if not out.has(dict(head, dt=x[0], delta=x[1]))]
    if not runs:
        sys.exit()
    p = Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=args.omega, c_s=0, c_t=0, n_nucleons=3)
    N = NeutronDeuteron(p, np.arange(1, 4)*np.pi/(1.5*(p.n_r + 1)*p.a)).set_coupling(pair_couplings(p, E_DEUTERON)).run(args.steps)
    start = time.perf_counter()
    engines = [QuartetPropagation(N), QuartetPropagation(N, True)]
    build = time.perf_counter() - start
    norms = [np.sqrt(np.sum(Q.sources**2, axis=1)) for Q in engines]
    infinite = np.array([reduction(N, *(x - N.contact for x in N.propagators(E + 1j*args.eps, E_DEUTERON))) for E in ENERGIES])
    done = {}
    for dt, delta in runs:
        n = round(args.t_max/dt)
        times = np.arange(n + 1)*dt
        exact = [np.array([exact_correlators(c, times, s) for c in x]) for x, s in ((N.full, True), (N.disc, False))]
        start, got, records, rotations = time.perf_counter(), [], [], 0
        for Q in engines:
            step = Q.step(dt)
            rotations += step.rotations
            res = [propagate(step, v, n, delta*np.linalg.norm(v), sinks=Q.sources) for v in Q.sources]
            got.append(np.array([r[0] for r in res]))
            records.append([r[1] for r in res])
            del step
        run = time.perf_counter() - start
        T, T_time = amplitudes(N, times, *got, args.eps), amplitudes(N, times, *exact, args.eps)
        size = np.abs(T_time).max((1, 2))
        if delta == 0:
            done[dt] = T

        def row(dt, T, err_corr="", weight="", rows="", run=""):
            err, late = (np.abs(x - y).max((1, 2))/size for x, y in ((T, T_time), (T_time, infinite)))
            out.append(dict(head, dt=dt, delta=delta, states=engines[0].basis.dim, states_disc=engines[1].basis.dim,
                            rotations=rotations, err_corr=err_corr, weight_delta=weight, kept=rows,
                            **{f"err_T_{E:g}": f"{x:.2e}" for E, x in zip(ENERGIES, err)},
                            err_T_time=f"{late.max():.2e}", build_time=round(build, 1), run_time=run))
            print(head, dt, delta, engines[0].basis.dim, "corr", err_corr, "T", err, "time", late.max(), "kept", rows, "run", run, flush=True)
        error = max(np.abs((x - y)/np.outer(a, a)[:, None]).max() for x, y, a in zip(got, exact, norms))
        weight = max(r.weight_delta/a**2 for rs, na in zip(records, norms) for r, a in zip(rs, na))
        kept = max(r.peak_rows/Q.basis.dim for rs, Q in zip(records, engines) for r in rs)
        row(dt, T, f"{error:.2e}", f"{weight:.2e}", round(kept, 3), round(run, 1))
    best = sorted(done)[:2]
    if len(best) == 2:
        f = (best[1]/best[0])**2
        delta = 0.0
        row("extrapolated", (f*done[best[0]] - done[best[1]])/(f - 1))
