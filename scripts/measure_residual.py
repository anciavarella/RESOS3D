"""Estimates of the error of the correlator without an exact reference, compared with the error.

    python scripts/measure_residual.py N_R WEIGHT ORBITAL ... [--l-max L] [--t-max T] [--dt DT] [--norm] [--threads N]

The arguments are those of scripts/measure_operator_product.py with the field separate. The columns are given for several times and are appended to data/explore_residual_phase.csv.

The file data/explore_residual.csv contains the results of the first version of the estimate, in which the phase of the correlator was not separated.

error      largest error of the correlator up to the time t
estimate   integral of |i dC/dt - <0| O(t) H O^dag |0>| up to t (residual in rlm3d/operator_product.py), which does not require the state of A nucleons
norm       |<0| O(t) O(t)^dag |0> - 1| and
energy     change of <0| O(t) H O(t)^dag |0> divided by the width of the energy of the source, both only with --norm, which requires the state of A nucleons
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_separated import parse  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.hamiltonian import hamiltonian_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.operator_product import Operator, apply_hamiltonian, keys, matrix_element, product_bra, residual, sector_hamiltonian  # noqa: E402
from rlm3d.separate_field import SparseSectors, evolve  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("weight", type=int)
    ap.add_argument("orbitals", nargs="+")
    ap.add_argument("--l-max", type=int, default=1)
    ap.add_argument("--t-max", type=float, default=0.3)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--norm", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    A, R, n = len(args.orbitals), (args.weight + 1)//2, round(args.t_max/args.dt)
    out = ResultsFile(ROOT/"data/explore_residual_phase.csv", ["l_max", "n_r", "source", "weight", "T", "dt", "t"])
    base = dict(l_max=args.l_max, n_r=args.n_r, source=" ".join(args.orbitals), weight=args.weight, T=args.t_max, dt=args.dt)
    steps = [round(n*k/12) for k in range(1, 13)]
    t = args.dt*np.arange(n + 1)
    if all(out.has(base | dict(t=round(float(t[i]), 5))) for i in steps):
        sys.exit()
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=A)
    terms = hamiltonian_terms(p)
    S, c, c_h, norm, energy, kept = SparseSectors(terms, p.n_modes, max(R, 2)), [], [], [], [], {}

    def after(i, y):
        ops = [Operator(S, x) for x in y]
        if i == 0:
            source = product_bra(ops)
            sets, h = sector_hamiltonian(terms, source, p.n_modes)
            number = keys(sets, p.n_modes)
            v = np.zeros(len(sets))
            v[np.searchsorted(number, keys(source.sets, p.n_modes))] = source.values.real
            kept.update(source=source, h_source=apply_hamiltonian(terms, source, p.n_modes), h=h, number=number, v=v)
        c.append(matrix_element(ops, kept["source"]))
        c_h.append(matrix_element(ops, kept["h_source"]))
        if args.norm:
            b, f = product_bra(ops), np.zeros(len(kept["v"]), complex)
            f[np.searchsorted(kept["number"], keys(b.sets, p.n_modes))] = b.values
            norm.append(np.vdot(f, f).real)
            energy.append(np.vdot(f, kept["h"] @ f).real)

    evolve(S, [parse(p, x) for x in args.orbitals], (1,)*A, R, "separate", args.dt, n, after_step=after, states=False, threads=args.threads)
    v, h = kept["v"], kept["h"]
    ref = expm_multiply(-1j*h, v.astype(complex), start=0, stop=t[-1], num=n + 1, endpoint=True) @ v
    width = np.linalg.norm(h @ v - (v @ (h @ v))*v)
    error, estimate = np.maximum.accumulate(abs(np.array(c) - ref)), residual(t, np.array(c), np.array(c_h))
    for i in steps:
        item = base | dict(t=round(float(t[i]), 5))
        if not out.has(item):
            row = item | dict(A=A, error=f"{error[i]:.2e}", estimate=f"{estimate[i]:.2e}", norm=f"{abs(norm[i] - 1):.2e}" if norm else "", energy=f"{abs(energy[i] - energy[0])/width:.2e}" if norm else "")
            out.append(row)
            print(*row.values(), sep=", ", flush=True)
