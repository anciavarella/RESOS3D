"""Correlator of A nucleons from separately evolved operators c(t) without the state of A nucleons, compared with the exact evolution in the sector of the source.

    python scripts/measure_operator_product.py N_R WEIGHT ORBITAL ... [--l-max L] [--field F] [--t-max T] [--dt DT] [--every K] [--no-reference] [--scale S] [--threads N]

The orbitals are those of scripts/measure_separated.py, and consecutive orbitals form pairs. The operators are evolved with rlm3d/separate_field.py without the state of the nucleons
(fields vacuum and separate), and the product is evaluated with rlm3d/operator_product.py every K steps. It is compared with the exact correlator and with that of pairs which evolve separately. The
expansion in connected parts of up to 1, 2, ... pairs is evaluated with the same operators.

Each run appends one row to data/explore_operator_product.csv and saves the correlators in data/explore_operator_product_<number>.npz.

states            number of states with the quantum numbers of the source that are connected to it (empty without a reference)
largest           largest number of amplitudes of a bra or a ket in the product
t01, t05          largest time in MeV^-1 up to which the error is below 0.01 and 0.05, where C(0) = 1
t10rel            as in scripts/measure_separated.py
pairs1, pairs2    t01 of the expansion with connected parts of up to 1 and 2 pairs
evolution, product, reference    times in seconds
"""
import argparse
from itertools import combinations
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_separate_field import window  # noqa: E402
from measure_separated import parse, relative_window  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.hamiltonian import hamiltonian_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.operator_product import Operator, connected, keys, matrix_element, product_bra, sector_hamiltonian  # noqa: E402
from rlm3d.separate_field import SparseSectors, evolve  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("weight", type=int)
    ap.add_argument("orbitals", nargs="+")
    ap.add_argument("--l-max", type=int, default=1)
    ap.add_argument("--field", choices=["vacuum", "separate"], default="separate")
    ap.add_argument("--t-max", type=float, default=0.4)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1, help="number of operators that are evolved at the same time")
    ap.add_argument("--no-reference", action="store_true")
    args = ap.parse_args()
    A, R = len(args.orbitals), (args.weight + 1)//2
    if A % 2 or args.weight % 2 == 0:
        ap.error("an even number of orbitals and an odd weight are required")
    out = ResultsFile(ROOT/"data/explore_operator_product.csv", ["l_max", "n_r", "source", "scale", "weight", "field", "T", "dt"])
    item = dict(l_max=args.l_max, n_r=args.n_r, source=" ".join(args.orbitals), scale=args.scale, weight=args.weight, field=args.field, T=args.t_max, dt=args.dt)
    if out.has(item):
        sys.exit()
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=4.0, c_s=-825.0*args.scale, c_t=-75.0*args.scale, n_nucleons=A)
    orbitals, terms = [parse(p, x) for x in args.orbitals], hamiltonian_terms(p)
    S = SparseSectors(terms, p.n_modes, max(R, 2))
    n, groups, sizes = round(args.t_max/args.dt), range(A//2), []
    t = args.dt*args.every*np.arange(n//args.every + 1)
    seconds, source = dict(evolution=0.0, product=0.0, reference=0.0), None
    c, expansion, last = [], {1: [], 2: []}, time.time()

    def after(i, y):
        global source, last
        if i % args.every:
            return
        now = time.time()
        seconds["evolution"] += now - last
        ops = [Operator(S, x) for x in y]
        if i == 0:
            source = product_bra(ops)
            parts.update({s: product_bra([ops[2*g + j] for g in s for j in (0, 1)]) for k in (1, 2) for s in combinations(groups, k)})
        c.append(matrix_element(ops, source, sizes=sizes))
        seconds["product"] += time.time() - now
        few = {s: matrix_element([ops[2*g + j] for g in s for j in (0, 1)], v) for s, v in parts.items()}
        for k in expansion:
            expansion[k].append(connected(few, A//2, min(k, A//2)))
        last = time.time()

    parts = {}
    evolve(S, orbitals, (1,)*A, R, args.field, args.dt, n, after_step=after, states=False, threads=args.threads)
    c, expansion = np.array(c), {k: np.array(v) for k, v in expansion.items()}
    # pairs that evolve separately, for which the rank 2 is exact. Their operators c^dag must not act on the other pairs
    y_pairs = []
    for g in groups:
        kept = {}
        evolve(S, orbitals[2*g:2*g + 2], (1, 1), 2, "vacuum", args.dt, n, after_step=lambda i, y: kept.update({i: Operator.from_bra(product_bra([Operator(S, x) for x in y]), p.n_modes)} if i % args.every == 0 else {}), states=False)
        y_pairs.append(kept)
    separate = np.array([matrix_element([y[i*args.every] for y in y_pairs], source) for i in range(len(t))])
    row = item | dict(n_modes=p.n_modes, A=A, states="", largest=max(x[1] for x in sizes))
    data = dict(t=t, product=c, separate=separate, pairs1=expansion[1], pairs2=expansion[2])
    names = ("t01", "t05", "conn", "t10rel", "pairs1", "pairs2")
    row |= dict.fromkeys(names, "")
    if not args.no_reference:
        start = time.time()
        sets, h = sector_hamiltonian(terms, source, p.n_modes)
        v = np.zeros(len(sets))
        v[np.searchsorted(keys(sets, p.n_modes), keys(source.sets, p.n_modes))] = source.values.real
        ref = expm_multiply(-1j*h, v.astype(complex), start=0, stop=t[-1], num=len(t), endpoint=True) @ v
        seconds["reference"] = time.time() - start
        data["exact"], conn = ref, ref - separate
        row |= dict(states=len(sets), t01=window(t, ~(abs(c - ref) < 0.01)), t05=window(t, ~(abs(c - ref) < 0.05)), conn=f"{abs(conn).max():.2e}",
                    t10rel=relative_window(t, abs(c - ref), conn), pairs1=window(t, ~(abs(expansion[1] - ref) < 0.01)), pairs2=window(t, ~(abs(expansion[2] - ref) < 0.01)))
        row |= {k: round(float(row[k]), 5) for k in names if k != "conn"}
    number = f"{int(time.time()*1e3) % 10**10:010d}"
    np.savez(ROOT/"data"/f"explore_operator_product_{number}.npz", **data, **{k: np.array(v) for k, v in item.items()})
    row |= dict(file=number) | {k: round(v, 1) for k, v in seconds.items()}
    out.append(row)
    print(*row.values(), sep=", ", flush=True)
