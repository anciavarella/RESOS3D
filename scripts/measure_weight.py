"""Error of the correlator of A nucleons as a function of the largest weight of the separately evolved operators c(t).

    python scripts/measure_weight.py scan N_R A WEIGHT [--l-max L] [--scale S] [--fields F ...] [--t-max T] [--dt DT]
    python scripts/measure_weight.py cutoff N_R A WEIGHT [--l-max L] [--scale S] [--times T ...] [--dt DT] [--deltas D ...]
    python scripts/measure_weight.py count [--l-max L ...] [--n-r N ...]

The weight 2 R - 1 is the number of operators c^dag and c in a product with R operators c. The products with a larger weight are deleted in the normal order of the
vacuum (field vacuum) or replaced by their contractions with the density of the preceding nucleons (field state). The couplings are those of scripts/measure_separate_field.py multiplied by S.

scan      appends to data/explore_weight.csv the largest times in MeV^-1 with an error below 0.01 and 0.05, where C(0) = 1. t01 and t05 are for the evolution over
          the full time, and half01 and half05 for the correlator from the squares of the amplitudes (at most 2 T).
cutoff    removes the coefficients with a magnitude of at most delta from all c(t) at the given times, for the first term of the source and the field vacuum, and
          appends to data/explore_weight_cutoff.csv the numbers of all and of the kept products for each weight and the change of the correlator. The
          evolution itself contains no cutoff, so that this is a lower limit for the number of products in a propagation.
count     prints the number of products of c(t) for each weight and the largest number of states of A nucleons with fixed quantum numbers.
"""
import argparse
from collections import Counter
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
from rlm3d.pair_scattering import one_radius_source  # noqa: E402
from rlm3d.prop_numba import quantum_number_codes  # noqa: E402
from rlm3d.separate_field import SparseSectors, cluster, correlators, derivative, evolve, exact, point_source  # noqa: E402


def setup(args, l_max, n_r):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=-825.0*args.scale, c_t=-75.0*args.scale, n_nucleons=args.A)
    source = one_radius_source(p, args.A) if n_r == 1 and args.A > 4 else point_source(p, args.A)
    return p, source, SparseSectors(hamiltonian_terms(p), p.n_modes, args.A)


def labels(p):
    """The code of the additive quantum numbers and the parity of l for every mode."""
    return [(int(x), int(np.sqrt(j % p.modes_per_radius//4)) % 2) for j, x in enumerate(quantum_number_codes(p))]


def products(p, rank):
    """Number of products c^dag_K c_M with r - 1 and r modes and the quantum numbers of the first mode for r = 1, ..., rank, and the counts of sets."""
    code = labels(p)
    sets = [Counter({(0, 0): 1})] + [Counter() for _ in range(rank)]
    for m in code:
        for k in range(rank, 0, -1):
            for q, n in sets[k - 1].items():
                sets[k][q[0] + m[0], (q[1] + m[1]) % 2] += n
    return [sum(n*sets[r][q[0] + code[0][0], (q[1] + code[0][1]) % 2] for q, n in sets[r - 1].items()) for r in range(1, rank + 1)], sets


def scan(args, base):
    out = ResultsFile(ROOT/"data/explore_weight.csv", ["l_max", "n_r", "A", "scale", "weight", "field", "T", "dt"])
    items = [base | dict(field=f, T=args.t_max, dt=args.dt) for f in args.fields]
    items = [x for x in items if not out.has(x)]
    if not items:
        return
    p, source, S = setup(args, args.l_max, args.n_r)
    n, t = round(args.t_max/args.dt), args.dt*np.arange(round(args.t_max/args.dt) + 1)
    psi0 = sum(x*evolve(S, m, (1,)*args.A, 1, "vacuum", args.dt, 0)[0] for x, m in source).real
    ref = exact(S, psi0, args.A, args.dt*np.arange(2*n + 1))
    for item in items:
        start = time.time()
        psi = sum(x*evolve(S, m, (1,)*args.A, (args.weight + 1)//2, item["field"], args.dt, n) for x, m in source)
        full, half = correlators(psi)
        row = item | dict(n_modes=p.n_modes, products=products(p, (args.weight + 1)//2)[0][-1])
        for name, e, s in (("t", abs(full - ref[:n + 1]), t), ("half", abs(half - ref[::2]), 2*t)):
            row |= {f"{name}{100*tol:02.0f}": round(float(window(s, ~(e < tol))), 5) for tol in (0.01, 0.05)}
        row |= dict(seconds=round(time.time() - start, 1))
        out.append(row)
        print(*row.values(), flush=True)


def cutoff(args, base):
    out = ResultsFile(ROOT/"data/explore_weight_cutoff.csv", ["l_max", "n_r", "A", "scale", "weight", "dt", "t", "delta"])
    if all(out.has(base | dict(dt=args.dt, t=t, delta=d)) for t in args.times for d in args.deltas):
        return
    p, source, S = setup(args, args.l_max, args.n_r)
    R, modes, dt = (args.weight + 1)//2, source[0][1], args.dt
    y = [cluster(S, (m,), min(R, j + 1)) for j, m in enumerate(modes)]

    def bra(y):
        psi = np.ones(1, complex)
        for j, x in enumerate(y):
            psi = S.multiply(1, psi, j, x)
        return psi

    def rhs(x):
        return derivative(S, 1, x, max(x), max(x), None)

    def add(x, h, d):
        return {r: x[r] + h*d[r] for r in x}

    psi0, steps = bra(y).real, {round(t/dt): t for t in args.times}
    ref = exact(S, psi0, args.A, dt*np.arange(max(steps) + 1))
    for i in range(1, max(steps) + 1):
        for j, x in enumerate(y):
            k1 = rhs(x)
            k2 = rhs(add(x, dt/2, k1))
            k3 = rhs(add(x, dt/2, k2))
            k4 = rhs(add(x, dt, k3))
            for h, k in ((dt/6, k1), (dt/3, k2), (dt/3, k3), (dt/6, k4)):
                x = add(x, h, k)
            y[j] = x
        if i not in steps:
            continue
        c = bra(y) @ psi0
        for d in args.deltas:
            item = base | dict(dt=dt, t=steps[i], delta=d)
            if out.has(item):
                continue
            z = [{r: v.multiply(abs(v) > d).tocsr() for r, v in x.items()} for x in y]
            row = item | dict(n_modes=p.n_modes, all=" ".join(str(sum(products(p, r)[0][-1] for x in y if r in x)) for r in range(1, R + 1)),
                              kept=" ".join(str(sum(x[r].nnz for x in z if r in x)) for r in range(1, R + 1)),
                              change=f"{abs(bra(z) @ psi0 - c):.2e}", weight_error=f"{abs(c - ref[i]):.2e}")
            out.append(row)
            print(*row.values(), sep=", ", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["scan", "cutoff", "count"])
    ap.add_argument("numbers", type=int, nargs="*", metavar="N_R A WEIGHT")
    ap.add_argument("--l-max", type=int, nargs="+", default=[1])
    ap.add_argument("--n-r", type=int, nargs="+", default=[5])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fields", nargs="+", choices=["vacuum", "state", "separate"], default=["vacuum", "state"])
    ap.add_argument("--t-max", type=float, default=0.1)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--times", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.1, 0.03, 0.01, 0.003, 0.001, 0.0001])
    args = ap.parse_args()
    if args.part == "count":
        for l in args.l_max:
            for n in args.n_r:
                p = Params(a=2.0, n_r=n, l_max=l, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=4)
                y, sets = products(p, 8)
                print(p.n_modes, "modes, products", {2*r + 1: f"{x:.1e}" for r, x in enumerate(y[:6])}, "states", {A: f"{max(sets[A].values()):.1e}" for A in (4, 6, 8)})
        sys.exit()
    if len(args.numbers) != 3 or args.numbers[2] % 2 == 0:
        ap.error("N_R, A, and an odd WEIGHT are required")
    args.n_r, args.A, args.weight = args.numbers
    args.l_max = args.l_max[0]
    base = dict(l_max=args.l_max, n_r=args.n_r, A=args.A, scale=args.scale, weight=args.weight)
    (scan if args.part == "scan" else cutoff)(args, base)
