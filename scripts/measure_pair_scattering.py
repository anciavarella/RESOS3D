"""Mean field, projection, and common exponent for the correlator of A nucleons, for tests of the scattering of pairs at l_max = 1.

    python scripts/measure_pair_scattering.py N_R A [--l-max L] [--scale S] [--methods M ...] [--ranks R ...] [--t-max T] [--dt DT]

The operators c c ... of the source are evolved with rlm3d/separate_field.py (field) or rlm3d/pair_scattering.py (projection and exponent), and the correlator is
compared with the exact one. The couplings are those of scripts/measure_separate_field.py multiplied by S. Each run appends one row to
data/explore_pair_scattering.csv, and runs that are in the file are skipped.

v              energy C_3S1 (l_max + 1)^2/(4 pi a r_1^2) of a pair at the first radius in MeV
t01, t05       largest time in MeV^-1 up to which the error is below 0.01 and 0.05, where C(0) = 1, for the evolution over the full time
half01, half05 the same for the correlator from the squares of the amplitudes, for which the operators are evolved for half the time (at most 2 T)
sector         number of states with the quantum numbers of the source
coefficients   number of coefficients with these quantum numbers in the last operator c(t) or in the exponent, for one source term
norm           norm of the state at the time T, which is 1 without truncation
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_separate_field import window  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.hamiltonian import hamiltonian_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_scattering import Charges, Exponent, evolve_exponent, evolve_projected, one_radius_source  # noqa: E402
from rlm3d.separate_field import Sectors, correlators, evolve, exact, point_source  # noqa: E402

METHODS = ("field", "projection", "exponent")


def coefficients(Q, method, modes, rank):
    if method == "exponent":
        return Exponent(Q.s, Q, modes, rank).n
    return sum(int(np.sum(Q.sets[r][None, :] - Q.sets[r - 1][:, None] == Q.mode[modes[-1]])) for r in range(1, rank + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("A", type=int)
    ap.add_argument("--l-max", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--t-max", type=float, default=0.2)
    ap.add_argument("--dt", type=float, default=0.0025)
    args = ap.parse_args()
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=4.0, c_s=-825.0*args.scale, c_t=-75.0*args.scale, n_nucleons=args.A)
    out = ResultsFile(ROOT/"data/explore_pair_scattering.csv", ["l_max", "n_r", "A", "scale", "method", "rank", "T", "dt"])
    items = [dict(l_max=args.l_max, n_r=args.n_r, A=args.A, scale=args.scale, method=m, rank=r, T=args.t_max, dt=args.dt) for r in args.ranks for m in args.methods]
    items = [x for x in items if not out.has(x)]
    if items:
        S = Sectors(hamiltonian_terms(p), p.n_modes, args.A)
        Q = Charges(S, p)
        source = one_radius_source(p, args.A) if args.n_r == 1 and args.A > 4 else point_source(p, args.A)
        n = round(args.t_max/args.dt)
        t, ref = args.dt*np.arange(n + 1), None
        sector = int(np.sum(Q.sets[args.A] == sum(Q.mode[m] for m in source[0][1])))
    for item in items:
        start, psi, r = time.time(), 0, item["rank"]
        for x, m in source:
            psi = psi + x*(evolve(S, m, (1,)*args.A, r, "state", args.dt, n) if item["method"] == "field" else
                           evolve_projected(S, Q, m, r, args.dt, n) if item["method"] == "projection" else evolve_exponent(S, Q, m, r, args.dt, n))
        if ref is None:
            ref = exact(S, psi[0].real, args.A, args.dt*np.arange(2*n + 1))
        full, half = correlators(psi)
        full, half = abs(full - ref[:n + 1]), abs(half - ref[::2])
        row = item | dict(n_modes=p.n_modes, v=round(-900*args.scale*(p.l_max + 1)**2/(4*np.pi*p.a*p.radius(1)**2), 2), states=S.dim[args.A], sector=sector,
                          coefficients=coefficients(Q, item["method"], source[0][1], r))
        for name, e, s in (("t", full, t), ("half", half, 2*t)):
            row |= {f"{name}{100*tol:02.0f}": round(float(window(s, ~(e < tol))), 5) for tol in (0.01, 0.05)}
        row |= dict(norm=f"{np.linalg.norm(psi[-1]):.3f}", seconds=round(time.time() - start, 1))
        out.append(row)
        print(*row.values(), flush=True)
