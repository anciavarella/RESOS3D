"""Correlator of A nucleons from separately evolved operators c(t) with the tuned couplings, with an estimate of the error where no exact reference exists.

    python scripts/measure_tuned.py N_R WEIGHT ORBITAL ... [--l-max L] [--t-max T] [--dt DT] [--every K] [--reference] [--no-trap] [--threads N]

The orbitals are those of scripts/measure_separated.py, and consecutive orbitals form pairs. The couplings C_S(r_n) and C_T(r_n) are those of wigner_couplings in rlm3d/tuning.py for two nucleons
in the same basis. The field is separate, and the product is evaluated with rlm3d/operator_product.py every K steps. With --reference the exact correlator is computed in the sector of the source.

The penalty of the center of mass also couples different pairs, and this part of the interaction increases with the radius. With --no-trap the penalty is omitted in the evolution, so that only the contact interaction
acts between the pairs, and the files are data/explore_tuned_free*.

Each run appends one row to data/explore_tuned.csv and saves the correlators in data/explore_tuned_<number>.npz, where hamiltonian is <0| O(t) H O^dag |0>.

v                 energy of a pair in 3S1 at the smallest radius of the source in MeV
states            number of states with the quantum numbers of the source that are connected to it, only with --reference
largest           largest number of amplitudes of a bra or a ket in the product
interaction       largest contribution of the interaction between the pairs (correlator minus that of pairs which evolve separately), with the exact correlator if it exists
est01, est10      largest time in MeV^-1 up to which the estimate of the error (residual in rlm3d/operator_product.py) is below 0.01, and below 0.1 times the interaction up to the same time or 0.001.
                  Here the interaction is obtained from the truncated correlator
t01, t10          the same with the error, only with --reference
"""
import argparse
from dataclasses import replace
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
from rlm3d.operator_product import Operator, apply_hamiltonian, keys, matrix_element, product_bra, residual, sector_hamiltonian  # noqa: E402
from rlm3d.separate_field import SparseSectors, evolve  # noqa: E402
from rlm3d.tuning import wigner_couplings  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("weight", type=int)
    ap.add_argument("orbitals", nargs="+")
    ap.add_argument("--l-max", type=int, default=1)
    ap.add_argument("--t-max", type=float, default=0.4)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--no-trap", action="store_true", help="evolution without the penalty of the center of mass, with the same couplings")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    A, R, n = len(args.orbitals), (args.weight + 1)//2, round(args.t_max/args.dt)
    if A % 2 or args.weight % 2 == 0:
        ap.error("an even number of orbitals and an odd weight are required")
    free = "_free" if args.no_trap else ""
    out = ResultsFile(ROOT/f"data/explore_tuned{free}.csv", ["l_max", "n_r", "source", "weight", "T", "dt", "every"])
    item = dict(l_max=args.l_max, n_r=args.n_r, source=" ".join(args.orbitals), weight=args.weight, T=args.t_max, dt=args.dt, every=args.every)
    if out.has(item):
        sys.exit()
    p = replace(wigner_couplings(Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=4.0, c_s=0, c_t=0)), n_nucleons=A)
    if args.no_trap:
        p = replace(p, omega=1e-6)
    terms, orbitals = hamiltonian_terms(p), [parse(p, x) for x in args.orbitals]
    S, c, c_h, sizes, pairs, source = SparseSectors(terms, p.n_modes, max(R, 2)), [], [], [], [], {}
    t = args.dt*args.every*np.arange(n//args.every + 1)

    def after(i, y):
        if i % args.every:
            return
        ops = [Operator(S, x) for x in y]
        if i == 0:
            source["s"] = product_bra(ops)
            source["h"] = apply_hamiltonian(terms, source["s"], p.n_modes)
        c.append(matrix_element(ops, source["s"], sizes=sizes))
        c_h.append(matrix_element(ops, source["h"], sizes=sizes))

    start = time.time()
    evolve(S, orbitals, (1,)*A, R, "separate", args.dt, n, after_step=after, states=False, threads=args.threads)
    seconds = time.time() - start
    for g in range(0, A, 2):
        x = []
        evolve(S, orbitals[g:g + 2], (1, 1), 2, "vacuum", args.dt, n, states=False,
               after_step=lambda i, y: x.append(Operator.from_bra(product_bra([Operator(S, z) for z in y]), p.n_modes)) if i % args.every == 0 else None)
        pairs.append(x)
    separate = np.array([matrix_element([x[i] for x in pairs], source["s"]) for i in range(len(t))])
    c = np.array(c)
    estimate, conn = residual(t, c, np.array(c_h)), c - separate
    r = min(int(x[:-2]) for x in args.orbitals)
    data, exact = dict(t=t, product=c, separate=separate, estimate=estimate, hamiltonian=np.array(c_h)), dict.fromkeys(("t01", "t10"), "")
    states = ""
    if args.reference:
        sets, h = sector_hamiltonian(terms, source["s"], p.n_modes)
        v = np.zeros(len(sets))
        v[np.searchsorted(keys(sets, p.n_modes), keys(source["s"].sets, p.n_modes))] = source["s"].values.real
        ref = expm_multiply(-1j*h, v.astype(complex), start=0, stop=t[-1], num=len(t), endpoint=True) @ v
        data["exact"], states, error, true = ref, len(sets), np.abs(c - ref), ref - separate
        exact = dict(t01=round(float(window(t, ~(error < 0.01))), 5), t10=round(float(relative_window(t, error, true)), 5))
    row = item | dict(n_modes=p.n_modes, A=A, v=round(sum(x[r - 1] for x in (p.c_s, p.c_t))*(p.l_max + 1)**2/(4*np.pi*p.a*p.radius(r)**2), 2), states=states,
                      largest=max(x[1] for x in sizes), interaction=f"{np.abs(true if args.reference else conn).max():.2e}", est01=round(float(window(t, ~(estimate < 0.01))), 5),
                      est10=round(float(relative_window(t, estimate, conn)), 5)) | exact
    number = f"{int(time.time()*1e3) % 10**10:010d}"
    np.savez(ROOT/"data"/f"explore_tuned{free}_{number}.npz", **data, **{k: np.array(v) for k, v in item.items()})
    row |= dict(file=number, seconds=round(seconds, 1))
    out.append(row)
    print(*row.values(), sep=", ", flush=True)
