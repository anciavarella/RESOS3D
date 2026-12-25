"""Error of the neutron-deuteron correlator with weight 3 with and without the mean field of the pair (operators c(t) of rlm3d/nd_separate.py).

    python scripts/measure_nd_field.py N_R L_MAX [--t-max T] [--dt DT] [--every K] [--weight5]

The lattice spacing is 2 fm and omega = 1 MeV, with the couplings C(L, r_n) of Stage 12 and two momenta. The sources are C|F_k> (point) and the states with the wavefunction of the deuteron (deuteron). One row for each time is appended to
data/explore_nd_field.csv. The errors are the largest error of the full correlator divided by the largest connected correlator at the same time.

connected      largest connected correlator divided by the largest full correlator at t = 0
deleted        error if the terms of rank 3 are deleted, and field with the mean field
half           error of <0| O(t/2) O^dag(-t/2) |0> without the field, which requires the state of three nucleons
formula        difference between the operators and the evolution of pairs (SeparateQuartet), relative to the full correlator at t = 0
weight5        error with weight 5, relative to the full correlator at t = 0, only with --weight5
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import NeutronDeuteron  # noqa: E402
from rlm3d.nd_separate import OperatorQuartet, SeparateQuartet  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.separate_field import SparseSectors  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--t-max", type=float, default=0.6)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--weight5", action="store_true")
    args = ap.parse_args()
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=1.0, c_s=0, c_t=0, n_nucleons=3)
    N = NeutronDeuteron(p, np.arange(1, 3)*np.pi/(1.5*(p.n_r + 1)*p.a)).set_coupling(pair_couplings(p, E_DEUTERON))
    bound = N.extended_pairs(np.minimum(N.kinetic(), 1.5) + E_DEUTERON + 1.5*p.omega)
    out = ResultsFile(ROOT/"data/explore_nd_field.csv", ["n_r", "l_max", "source", "dt", "t"])
    n = round(args.t_max/args.dt)
    times = args.dt*args.every*np.arange(n//args.every + 1)
    for source, s in (("point", None), ("deuteron", bound)):
        if out.has(dict(n_r=args.n_r, l_max=args.l_max, source=source, dt=args.dt, t=round(times[-1], 5))):
            continue
        Q, O = SeparateQuartet(N, s), OperatorQuartet(N, s)
        exact, disc = Q.exact(times, 150)
        formula, half = Q.truncated(times)[0], Q.half_time(times)
        deleted, field = (O.correlator(x, args.dt, n, args.every) for x in (False, True))
        factor, scale, top = exact[0, 0, 0]/deleted[0, 0, 0], np.abs(exact[0]).max(), lambda x: np.abs(x).max(axis=(1, 2))
        five = np.full(len(times), np.nan)
        if args.weight5:
            O.sectors = SparseSectors(O.terms, len(O.modes), 3)
            five = top(factor*O.correlator(False, args.dt, n, args.every, rank=3) - exact)/scale
        conn = top(exact - disc)
        for i, t in enumerate(times):
            row = dict(n_r=args.n_r, l_max=args.l_max, source=source, dt=args.dt, t=round(t, 5), modes=len(O.modes), connected=round(conn[i]/scale, 4),
                       deleted=round(top(factor*deleted - exact)[i]/conn[i], 4), field=round(top(factor*field - exact)[i]/conn[i], 4), half=round(top(half - exact)[i]/conn[i], 4),
                       formula=f"{top(factor*deleted - formula)[i]/scale:.1e}", weight5=f"{five[i]:.1e}" if args.weight5 else "")
            out.append(row)
            print(*row.values(), flush=True)
