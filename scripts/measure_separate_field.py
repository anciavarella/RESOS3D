"""Correlators of A nucleons from separately evolved clusters of c with a cutoff of the rank and a mean field.

    python scripts/measure_separate_field.py scan N_R A [--l-max L] [--scale S] [--groups 1+1+1 ...] [--ranks R ...] [--fields F ...] [--t-max T] [--dt DT] [--d3 D]
    python scripts/measure_separate_field.py summary

scan     evolves the clusters with rlm3d/separate_field.py and compares the correlator with the exact one. The couplings are those of
         the settings below and are not tuned. Rows are appended to data/explore_separate_field.csv, and runs that are in the file are skipped.
summary  prints the largest times up to which the error is below 0.01 and 0.05 (absolute, with C(0) = 1) and below 0.05 relative to |C(t)|.

groups   sizes of the clusters from left to right. The default is one nucleon in each.
rank     largest number of operators c in a term of X(t)
field    vacuum (removed terms are deleted), state, or separate (see rlm3d/separate_field.py)
form     full: <0| O(t) O^dag |0>. half: sum of the squares of the amplitudes of <0| O(t/2), which requires half the evolution time.
states   number of states of A nucleons without the use of the quantum numbers
stored   number of coefficients of all X(t) for one source term without the use of the quantum numbers
norm     norm of the bra <0| O(t) (form full) or <0| O(t/2) (form half) for the first source term, which is 1 without truncation
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.hamiltonian import hamiltonian_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.separate_field import FIELDS, Sectors, correlators, evolve, exact, point_source  # noqa: E402
from rlm3d.triton_propagation import three_body_terms  # noqa: E402

FILE = ROOT/"data/explore_separate_field.csv"
GRID = 0.0125       # MeV^-1, distance of the times at which the bra is stored
KEYS = ["a", "n_r", "l_max", "omega", "c_s", "c_t", "d_3", "A", "groups", "rank", "field", "dt"]


def scan(args):
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=4.0, c_s=-825.0*args.scale, c_t=-75.0*args.scale, n_nucleons=args.A)     # scale 1: -900 MeV fm^3 in 3S1 and -600 in 1S0
    base = dict(a=p.a, n_r=p.n_r, l_max=p.l_max, omega=p.omega, c_s=p.c_s, c_t=p.c_t, d_3=args.d3, A=args.A)
    out = ResultsFile(FILE, [*KEYS, "form", "t"])
    runs = [(g, r, f) for g in args.groups or ["+".join("1"*args.A)] for r in args.ranks for f in args.fields]
    runs = [x for x in runs if not out.has(base | dict(groups=x[0], rank=x[1], field=x[2], dt=args.dt, form="full", t=0.0))]
    if not runs:
        return
    every, n = round(GRID/args.dt), round(args.t_max/GRID)
    if abs(every*args.dt - GRID) > 1e-12:
        raise ValueError("dt has to divide the distance of the times")
    terms = hamiltonian_terms(p) + (three_body_terms(p, np.full(p.n_r, args.d3)) if args.d3 else [])
    S = Sectors(terms, p.n_modes, args.A)
    source = point_source(p, args.A)
    ref = None
    for name, rank, field in runs:
        groups, start = tuple(int(x) for x in name.split("+")), time.time()
        psi = [x*evolve(S, m, groups, rank, field, args.dt, n*every, every) for x, m in source]
        norm, total = np.linalg.norm(psi[0], axis=1)/source[0][0], sum(psi)
        if ref is None:
            ref = exact(S, total[0].real, args.A, GRID*np.arange(2*n + 1))
        stored = sum(S.dim[r - g]*S.dim[r] for g, b in zip(groups, np.cumsum(groups)) for r in range(g, min(max(rank, g), b) + 1))
        seconds = round(time.time() - start, 1)
        for form, c, step in zip(("full", "half"), correlators(total), (1, 2)):
            for i, x in enumerate(c):
                out.append(base | dict(groups=name, rank=rank, field=field, dt=args.dt, form=form, t=round(i*step*GRID, 6), states=S.dim[args.A], stored=stored,
                                       exact=f"{abs(ref[i*step]):.4e}", err=f"{abs(x - ref[i*step]):.3e}", norm=f"{norm[i]:.5f}", seconds=seconds))
        print(args.l_max, args.scale, args.n_r, args.A, name, rank, field, f"{seconds} s", flush=True)


def window(t, bad):
    """Largest time before the first one that is marked in bad."""
    i = np.flatnonzero(bad)
    return t[i[0] - 1] if len(i) else t[-1]


def summary():
    runs = {}
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            runs.setdefault(tuple(r[k] for k in ["d_3", "l_max", "c_s", "n_r", "A", "groups", "rank", "field", "dt", "form"]), []).append(r)
    print("d_3 l_max c_s n_r A groups rank field dt form | states stored | T(err < 0.01) T(err < 0.05) T(relative error < 0.05) of T")
    for key, rows in sorted(runs.items(), key=lambda x: (x[0][0], int(x[0][1]), float(x[0][2]), int(x[0][3]), int(x[0][4]), *x[0][5:])):
        t, e, c = (np.array([float(r[k]) for r in rows]) for k in ("t", "err", "exact"))
        print(*key, "|", rows[0]["states"], rows[0]["stored"], "|", *(f"{window(t, ~(x < tol)):.4g}" for x, tol in ((e, 0.01), (e, 0.05), (e/c, 0.05))), f"{t[-1]:g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("summary")
    s = sub.add_parser("scan")
    s.add_argument("n_r", type=int)
    s.add_argument("A", type=int)
    s.add_argument("--l-max", type=int, default=0)
    s.add_argument("--scale", type=float, default=1.0, help="factor of both contact couplings")
    s.add_argument("--groups", nargs="+")
    s.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    s.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS))
    s.add_argument("--t-max", type=float, default=0.3)
    s.add_argument("--dt", type=float, default=0.00625)
    s.add_argument("--d3", type=float, default=0.0)
    args = ap.parse_args()
    summary() if args.part == "summary" else scan(args)
