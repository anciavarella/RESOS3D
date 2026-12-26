"""Two deuterons with S = 2 from two separately evolved products c c with a mean field from the other pair (rlm3d/pair_field.py). The rank 3 uses the explicit equations of motion of FastPairFields.

    python scripts/measure_pair_field.py N_R L_MAX DISTANCE [--t-max T] [--dt DT] [--every K] [--runs RANK:FIELD ...] [--processes N]

The source contains the wavefunctions of two deuterons and a Gaussian function of their distance with the center DISTANCE in fm and the width 1.875 fm, for a = 2 fm, omega = 1 MeV, and the couplings C(L, r_n). The correlators are relative to that at t = 0. One row for each time and form is appended to data/explore_pair_field.csv.

form        rank and field of the pair operators, for example 3:second. The rank 3 is the weight 4. The fields none, second, and both are described in rlm3d/pair_field.py.
            weight3, weight4, and weight5 are the forms of rlm3d/dd_separate.py without a field, where weight4 is equal to 3:none
connected   magnitude of the connected correlator from the exact evolution
error       magnitude of the error of the correlator divided by connected
dt          time step of the operators. The forms weight3, weight4, and weight5 have no time step
"""
import argparse
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, Params  # noqa: E402
from rlm3d.dd_separate import SeparateDeuterons  # noqa: E402
from rlm3d.exact4b import TwoDeuterons  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import lanczos  # noqa: E402
from rlm3d.nd_propagation import exact_correlators  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.pair_field import FastPairFields, PairFields  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("distance", type=float)
    ap.add_argument("--t-max", type=float, default=0.4)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--runs", nargs="+", default=["3:none", "2:second", "2:both", "3:second", "3:both"])
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=1.0, c_s=0, c_t=0, n_nucleons=4)
    T, b2 = TwoDeuterons(p, pair_couplings(p, E_DEUTERON)), HBARC**2/(4*p.m_n*p.omega)

    def F(x, y, z):
        rho = np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0))
        return np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b2) - (rho - args.distance)**2/(2*1.875**2))
    F_K = T.multipoles(F)
    source, n = T.deuteron_source(F_K, T.deuterons()), round(args.t_max/args.dt)
    times = args.dt*args.every*np.arange(n//args.every + 1)
    exact = 2*exact_correlators(lanczos(T.apply, T.project(source), source[None], 150), times, False)[:, 0]
    disc = exact_correlators(lanczos(lambda x: T.apply(x, True), source, source[None], 150), times, False)[:, 0]
    connected = np.abs(exact - disc)/abs(exact[0])
    out = ResultsFile(ROOT/"data/explore_pair_field.csv", ["n_r", "l_max", "distance", "form", "dt", "t"])

    def write(form, c, seconds, dt):
        for i, t in enumerate(times):
            row = dict(n_r=args.n_r, l_max=args.l_max, distance=args.distance, form=form, dt=dt, t=round(t, 5))
            if not out.has(row):
                out.append(row | dict(modes=2*p.n_r*(p.l_max + 1)**2, connected=f"{connected[i]:.4g}", error=f"{abs(c[i]/c[0] - exact[i]/exact[0])/connected[i]:.4g}", seconds=round(seconds, 1)))
        print(form, *(f"{abs(c[i]/c[0] - exact[i]/exact[0])/connected[i]:.3f}" for i in range(len(times))), round(seconds, 1), flush=True)
    print("connected", *connected.round(4))
    for form, c in zip(("weight5", "weight3", "weight4"), SeparateDeuterons(T, source[None]).correlators(times)):
        write(form, c[:, 0, 0], 0.0, "")
    ranks = {int(run.split(":")[0]) for run in args.runs}
    P, fast = PairFields(T, [F_K]) if ranks != {3} else None, FastPairFields(T, F_K)
    with get_context("fork").Pool(args.processes) as pool:
        for run in args.runs:
            rank, field = run.split(":")
            if out.has(dict(n_r=args.n_r, l_max=args.l_max, distance=args.distance, form=run, dt=args.dt, t=round(times[-1], 5))):
                continue
            start = time.time()
            parallel = lambda f, jobs: pool.map(f, jobs, chunksize=1)
            c = fast.correlator(field, args.dt, n, args.every, map=parallel) if rank == "3" else P.correlator(int(rank), field, args.dt, n, args.every, map=parallel)[:, 0, 0]
            write(run, c, time.time() - start, args.dt)
