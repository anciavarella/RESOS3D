"""The integral equation in time for two deuterons with total spin 2 against the exact evolution of four nucleons.

    python scripts/measure_dd_integral.py A_FM N_R L_MAX [--t-max T] [--dt DT] [--levels N] [--exact]

The equation is solved for dt, dt/2, ... (levels values) in real time, and the correlator is extrapolated in dt^2. The coupling is C_3S1(r_n) of
scattering_couplings, omega = 0, and the source is that of scripts/measure_factorized.py. With --exact the correlator is compared with the evolution of
all amplitudes of the four nucleons (possible for N_r (l_max + 1)^2 up to about 27). The rows are appended to data/explore_dd_integral.csv. No operator is
truncated.

unknowns    number of complex coefficients of the amplitude f at one time
conn        largest magnitude of the connected correlator, relative to the correlator at t = 0
err         largest error of the extrapolated correlator relative to the exact one, on the same scale
err_dt      largest difference between the extrapolations with all values of dt and without the largest one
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
from rlm3d.dd_integral import DISCONNECTED, Kernel, extrapolate, solve_time  # noqa: E402
from rlm3d.factorized import FourNucleons  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.tuning import scattering_couplings  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--t-max", type=float, default=0.5)
    ap.add_argument("--dt", type=float, default=0.025)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    row = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, T=args.t_max, dt=args.dt, levels=args.levels)
    out = ResultsFile(ROOT/"data/explore_dd_integral.csv", list(row))
    if out.has(row):
        sys.exit()
    p = scattering_couplings(Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    c, p = np.add(p.c_s, p.c_t), replace(p, n_nucleons=4)
    K, n = Kernel(p, c), round(args.t_max/args.dt)
    phi, start = [K.source(0.2, 4.0)], time.perf_counter()
    runs = [solve_time(K, phi, args.dt/2**k, n*2**k)[:, 0, 0] for k in range(args.levels)]
    seconds = time.perf_counter() - start
    full = extrapolate(runs)
    err_dt = np.abs(full - extrapolate(runs[1:])[::2]).max()/abs(full[0])
    disc = extrapolate([solve_time(K, phi, args.dt/2**k, n*2**k, terms=DISCONNECTED)[:, 0, 0] for k in range(max(args.levels - 1, 1))])
    err = ""
    if args.exact:
        Q = FourNucleons(p, c)
        x = Q.source(0.2, 4.0)
        sink, y, want = 4*Q.antisymmetrize(x), x.astype(complex), [np.sum(4*Q.antisymmetrize(x)*x)]
        for _ in range(n):
            y = Q.evolve(y, (0, 1, 2, 3), args.dt)
            want.append(np.sum(sink*y))
        err = f"{np.abs(full/full[0] - np.array(want)/want[0]).max():.2e}"
    row.update(unknowns=int(K.on.sum())*p.n_r**3, conn=f"{np.abs(full - disc).max()/abs(full[0]):.3e}", err=err, err_dt=f"{err_dt:.2e}", seconds=round(seconds, 1))
    out.append(row)
    print(row)
