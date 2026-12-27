"""Dependence of the error of the separate operators on the interaction and on the hopping (C0 of TRUNCATION_PLAN.md).

    python scripts/measure_separate_scaling.py [--a A_FM] [--L L] [--A A] [--rank RANK] [--field FIELD] [--factors F ...] [--dt DT] [--t-max T]

The couplings are multiplied by f_V and the hopping by f_h (the mass is divided by f_h) for all pairs of the given factors. The operators are evolved with rlm3d/separate_sparse.py for nucleons at one site, and the
reference is the state with the same Trotter circuit, as in the part sparse of measure_cubic.py. For each pair the error of the correlator at the times of the steps is appended to data/explore_separate_scaling.csv.
After the runs, the powers of the fit error = c f_V^alpha f_h^beta t^gamma to the errors between 1e-7 and 1e-2 are printed.
"""
import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.cubic import lattice_params, point_nucleons, product_source, quantum_number_codes, trotter_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.prop_numba import NucleonBasis, propagate  # noqa: E402
from rlm3d.separate_sparse import SparseOperators  # noqa: E402

FILE = ROOT/"data/explore_separate_scaling.csv"
KEYS = ["a", "L", "A", "rank", "field", "dt", "T", "f_V", "f_h"]


def run(args):
    out = ResultsFile(FILE, KEYS)
    base = lattice_params(args.a, args.L)
    n = round(args.t_max/args.dt)
    for f_V in args.factors:
        for f_h in args.factors:
            item = dict(a=args.a, L=args.L, A=args.A, rank=args.rank, field=args.field, dt=args.dt, T=args.t_max, f_V=f_V, f_h=f_h)
            if out.has(item):
                continue
            p = replace(base, c_s=f_V*base.c_s, c_t=f_V*base.c_t, m_n=base.m_n/f_h)
            source = product_source(p, point_nucleons(args.A), False)
            (modes, x0), = source.items()
            B = NucleonBasis(p, modes, codes=quantum_number_codes(p))
            ref = propagate(B.compile(trotter_terms(p, args.dt)), B.vector(source), n)[0][:, 0]
            X, c = SparseOperators(p, modes[::-1], args.dt, args.rank, args.field), [1.0]
            for _ in range(n):
                X.step()
                c.append(x0**2*X.vacuum_element(modes))
            err = np.abs(np.array(c) - ref)
            out.append(item | dict(hopping=round(p.hopping, 4), err=" ".join(f"{x:.3e}" for x in err)))
            print(f"f_V={f_V} f_h={f_h} error at T/4, T/2, T:", *(f"{err[k]:.2e}" for k in (n//4, n//2, n)), flush=True)


def fit(args):
    """Least squares fit of log(error) with the logarithms of the two factors and of the time."""
    x, y = [], []
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            if all(str(r[k]) == str(v) for k, v in dict(a=args.a, L=args.L, A=args.A, rank=args.rank, field=args.field, dt=args.dt, T=args.t_max).items()):
                err = np.array(r["err"].split(), float)
                for k in np.flatnonzero((err > 1e-7) & (err < 1e-2)):
                    x.append([1.0, np.log(float(r["f_V"])), np.log(float(r["f_h"])), np.log(k*args.dt)])
                    y.append(np.log(err[k]))
    x, y = np.array(x), np.array(y)
    c, *_ = np.linalg.lstsq(x, y, rcond=None)
    rms = np.sqrt(np.mean((x @ c - y)**2))
    print(f"{len(y)} points, error = c f_V^{c[1]:.2f} f_h^{c[2]:.2f} t^{c[3]:.2f}, deviation of log(error) {rms:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--a", type=float, default=4.0)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--A", type=int, default=3)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--field", default="separate")
    ap.add_argument("--factors", type=float, nargs="+", default=[0.5, 0.7071, 1.0, 1.4142, 2.0])
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--t-max", type=float, default=0.2)
    args = ap.parse_args()
    run(args)
    fit(args)
