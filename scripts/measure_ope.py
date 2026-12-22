"""The fast engine with one pion exchange against the exact reference in the same basis (Stage 8).

    python scripts/measure_ope.py error A_FM N_R L_MAX [--dt DT ...] [--t-max T] [--save]
    python scripts/measure_ope.py cost NUCLEONS N_R L_MAX

error  All correlators between the sources of the full estimator are propagated, for the channels 1S0 and
       3S1. The largest error of a correlator divided by the square root of the two norms of the sources is
       err_corr. The error of the amplitude is obtained with the evolution time T (err_T) and with the exact
       correlators for the same time (err_T_time), relative to the exact amplitude for infinite time.
       The rows are appended to data/stage8_ope_error.csv. With --save the correlators are stored.
cost   Number of states and rotations, and the times, for A nucleons with a = 1 fm, appended to
       data/stage8_ope_cost.csv. For A > 2 no three-body interaction is included.

The parameters are omega = 4 MeV, R_0 = 1.2 fm, and epsilon = 4 MeV. No operator is truncated (delta = 0).
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.continuum import p_k_inverse  # noqa: E402
from rlm3d.estimator import fourier  # noqa: E402
from rlm3d.io import ResultsFile, data_name, save_new  # noqa: E402
from rlm3d.ope_estimator import real_axis, tuned_references  # noqa: E402
from rlm3d.prop_numba import NucleonBasis, propagate  # noqa: E402

OMEGA, R_0, EPS = 4.0, 1.2, 4.0
ENERGIES = np.array([1.0, 2.0, 5.0, 10.0, 15.0, 20.0])


def exact_transform(e, a, z, t_max):
    """-i int_0^t_max dt exp(i z t) of the matrix of the exact correlators, from the spectrum."""
    d = z - e
    f = 1.0 if np.isinf(t_max) else 1 - np.exp(1j*d*t_max)
    return a.T @ ((f/d)[:, None]*a)


def error(args):
    out = ResultsFile(ROOT/"data/stage8_ope_error.csv", ["a", "n_r", "l_max", "T", "dt"])
    a, n_r, l_max = args.sizes
    n_r, l_max = int(n_r), int(l_max)
    todo = [dt for dt in args.dt
            if args.save or not out.has(dict(a=a, n_r=n_r, l_max=l_max, T=args.t_max, dt=dt))]
    if not todo:
        return
    p, refs = tuned_references(Params(a=a, n_r=n_r, l_max=l_max, omega=OMEGA, c_s=0, c_t=0, r_0=R_0))
    rows = {dt: [] for dt in todo}
    for name, R in refs.items():
        sources = [R.basis.mode_source(v) for v in R.vectors.T]
        N = NucleonBasis(p, next(iter(sources[0])))
        v = np.array([N.vector(s) for s in sources])
        norm = np.linalg.norm(v, axis=1)
        e, u = la.eigh(R.basis.dense(R.c))
        w = u.T @ R.vectors
        for dt in todo:
            start, steps = time.perf_counter(), round(args.t_max/dt)
            step = N.step(dt)
            t_prep, times = time.perf_counter() - start, np.arange(steps + 1)*dt
            runs = [propagate(step, x, steps, sinks=v) for x in v]
            x = np.array([r[0] for r in runs]).transpose(1, 0, 2)
            assert all(r[1].n_delta == 0 for r in runs)
            t_run = time.perf_counter() - start - t_prep
            y = np.einsum('ki,tk,kj->tij', w, np.exp(-1j*np.outer(times, e)), w, optimize=True)
            err = (np.abs(x - y).max(axis=0)/np.outer(norm, norm))
            path = ROOT/"data"/data_name("correlator", name, p, dt, args.t_max, f"fast_R{R_0:g}")
            if args.save and not path.exists():
                save_new(path, times=times, correlators=x, momenta=R.momenta, r_0=R_0, c_s=p.c_s, c_t=p.c_t,
                         contact=R.contact, delta=0.0,
                         **{f"record_{k}": q for k, q in runs[0][1].as_dict().items()})
            shape = x.shape
            for E in ENERGIES:
                z = E + 1j*EPS
                g = np.array([fourier(times, c, [E], EPS, R.e_cm)[0]
                              for c in x.reshape(shape[0], -1).T]).reshape(shape[1:])
                T = [R.amplitude(z, g=q) for q in (g, exact_transform(e, w, z + R.e_cm, args.t_max),
                                                   exact_transform(e, w, z + R.e_cm, np.inf))]
                pk = [real_axis(p_k_inverse(q, z), z, R.continuum.waves)[0, 0] for q in T]
                size = np.abs(T[2]).max()
                rows[dt].append(dict(
                    a=a, n_r=n_r, l_max=l_max, T=args.t_max, dt=dt, channel=name, E=E, eps=EPS,
                    states=N.dim, rotations=step.rotations, prep_time=round(t_prep, 2),
                    run_time=round(t_run, 2), weight_delta=0.0, err_corr=f"{err.max():.3e}",
                    err_point=f"{err[0, 0]:.3e}", err_T=f"{np.abs(T[0] - T[2]).max()/size:.3e}",
                    err_T_time=f"{np.abs(T[1] - T[2]).max()/size:.3e}", pk=round(pk[0], 5),
                    pk_time=round(pk[1], 5), pk_exact=round(pk[2], 5)))
            print(name, a, n_r, l_max, dt, f"states {N.dim} err_corr {err.max():.2e} err_T",
                  max(float(r["err_T"]) for r in rows[dt] if r["channel"] == name),
                  f"prep {t_prep:.0f} s run {t_run:.0f} s", flush=True)
    for dt in todo:
        if not out.has(dict(a=a, n_r=n_r, l_max=l_max, T=args.t_max, dt=dt)):
            for r in rows[dt]:
                out.append(r)


def cost(args):
    out = ResultsFile(ROOT/"data/stage8_ope_cost.csv", ["A", "n_r", "l_max"])
    A, n_r, l_max = (int(x) for x in args.sizes)
    if out.has(dict(A=A, n_r=n_r, l_max=l_max)):
        return
    p = Params(a=1.0, n_r=n_r, l_max=l_max, omega=OMEGA, c_s=-300.0, c_t=20.0, r_0=R_0, n_nucleons=A)
    start = time.perf_counter()
    N = NucleonBasis(p, range(A))
    step = N.step(0.0025)
    prep = time.perf_counter() - start
    v = np.zeros(N.dim)
    v[0] = 1.0
    propagate(step, v, 1)
    norm = []
    _, rec = propagate(step, v, 5, max_seconds=20, after_step=lambda k, y, r: norm.append(np.linalg.norm(y)))
    row = dict(A=A, n_r=n_r, l_max=l_max, n_modes=p.n_modes, states=N.dim, rotations=step.rotations,
               memory_mb=round((step.memory + N.states.nbytes + N.keys.nbytes)/1e6, 1),
               peak_memory_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e3),
               prep_time=round(prep, 1), step_time=f"{rec.wall_time/len(norm):.3g}",
               norm_error=f"{abs(norm[-1] - 1):.1e}")
    out.append(row)
    print(row, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["error", "cost"])
    ap.add_argument("sizes", type=float, nargs=3)
    ap.add_argument("--dt", type=float, nargs="+", default=[0.005, 0.0025, 0.00125])
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    dict(error=error, cost=cost)[args.part](args)
