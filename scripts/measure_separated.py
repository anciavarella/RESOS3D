"""Error of separately evolved operators c(t) for nucleons that are separated in space, with a cutoff of the weight and of the coefficients.

    python scripts/measure_separated.py N_R WEIGHT ORBITAL ... [--l-max L] [--field F] [--delta D] [--t-max T] [--dt DT] [--scale S]

An ORBITAL is the number of the radius, the direction, and the component (0 to 3 for p up, n up, p down, n down). The direction s is l = 0, and u and d are the combinations
(Y_00 + Y_10)/sqrt(2) and (Y_00 - Y_10)/sqrt(2), which are on opposite sides of the origin (l_max = 1 or larger). For example, 2u0 2u1 2d0 2d1 are two pairs with S = 2
at the second radius on opposite sides. Consecutive orbitals form pairs.

The operators are evolved as in scripts/measure_weight.py, and coefficients below delta are removed after every step. The correlator is compared with the exact one. It
is also compared with the correlator of pairs that evolve separately (without an interaction between different pairs, with the antisymmetrization). The difference of the exact correlator and
that of the separate pairs is the contribution of the interaction between the pairs.

Each run appends one row to data/explore_separated.csv and saves the correlators in data/explore_separated_<number>.npz, where number is the column file.

t01, t05, half01, half05   as in scripts/measure_weight.py
conn              largest magnitude of the contribution of the interaction between the pairs up to T
t10rel, half10rel largest time up to which the error is below 0.1 times the largest magnitude of this contribution up to the same time or below 0.001
kept              largest number of coefficients in all c(t) for the weights 1, 3, ... during the run
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_separate_field import window  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.hamiltonian import hamiltonian_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.separate_field import SparseSectors, correlators, evolve, exact  # noqa: E402


def parse(p, name):
    """The dictionary {mode: amplitude} of an orbital."""
    n, side, k = int(name[:-2]), name[-2], int(name[-1])
    if not 1 <= n <= p.n_r or side not in "sud" or k > 3 or (side != "s" and p.l_max < 1):
        raise ValueError(f"unknown orbital {name}")
    first = (n - 1)*p.modes_per_radius + k
    s = math.sqrt(0.5)
    return {first: 1.0} if side == "s" else {first: s, first + 8: s if side == "u" else -s}


def separate_pairs(S, orbitals, times):
    """<0| O(t) for pairs that evolve without an interaction between different pairs."""
    pairs = []
    for i in range(0, len(orbitals), 2):
        x = evolve(S, orbitals[i:i + 2], (1, 1), 1, "vacuum", 1.0, 0)[0]
        pairs.append(expm_multiply(-1j*S.h[2], x, start=0, stop=times[-1], num=len(times), endpoint=True))
    out = []
    for k in range(len(times)):
        psi = pairs[0][k]
        for j, x in enumerate(pairs[1:], 1):
            psi = S.multiply(2, psi, 2*j, {2: sp.csr_matrix(x[k][None, :])})
        out.append(psi)
    return np.array(out)


def relative_window(times, error, conn):
    return window(times, ~(error <= np.maximum(0.1*np.maximum.accumulate(abs(conn)), 1e-3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("weight", type=int)
    ap.add_argument("orbitals", nargs="+")
    ap.add_argument("--l-max", type=int, default=1)
    ap.add_argument("--field", choices=["vacuum", "state", "separate"], default="state")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--t-max", type=float, default=0.4)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    A, R = len(args.orbitals), (args.weight + 1)//2
    if A % 2 or args.weight % 2 == 0:
        ap.error("an even number of orbitals and an odd weight are required")
    out = ResultsFile(ROOT/"data/explore_separated.csv", ["l_max", "n_r", "source", "scale", "weight", "field", "delta", "T", "dt"])
    item = dict(l_max=args.l_max, n_r=args.n_r, source=" ".join(args.orbitals), scale=args.scale, weight=args.weight, field=args.field, delta=args.delta, T=args.t_max, dt=args.dt)
    if out.has(item):
        sys.exit()
    start = time.time()
    p = Params(a=2.0, n_r=args.n_r, l_max=args.l_max, omega=4.0, c_s=-825.0*args.scale, c_t=-75.0*args.scale, n_nucleons=A)
    orbitals = [parse(p, x) for x in args.orbitals]
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, A)
    n, kept = round(args.t_max/args.dt), np.zeros(R, int)

    def after(i, y):
        kept[:] = np.maximum(kept, [sum(int(np.sum(abs(x[r].data) > 1e-14)) for x in y if r in x) for r in range(1, R + 1)])

    psi = evolve(S, orbitals, (1,)*A, R, args.field, args.dt, n, delta=args.delta, after_step=after)
    psi0, t = psi[0].real, args.dt*np.arange(2*n + 1)
    if abs(psi0 @ psi0 - 1) > 1e-12:
        ap.error("the orbitals are not orthogonal")
    ref, pairs = exact(S, psi0, A, t), separate_pairs(S, orbitals, t) @ psi0
    full, half = correlators(psi)
    conn, ef, eh = ref - pairs, abs(full - ref[:n + 1]), abs(half - ref[::2])
    name = f"explore_separated_{len(list((ROOT/'data').glob('explore_separated_*.npz'))):03d}_{int(time.time()*1e3) % 10**7:07d}"
    np.savez(ROOT/"data"/f"{name}.npz", t=t, exact=ref, pairs=pairs, full=full, half=half, **{k: np.array(v) for k, v in item.items()})
    row = item | dict(n_modes=p.n_modes, A=A, energy=round(float(psi0 @ (S.h[A] @ psi0)), 2))
    for a, e, s in (("t", ef, t[:n + 1]), ("half", eh, t[::2])):
        row |= {f"{a}{100*tol:02.0f}": round(float(window(s, ~(e < tol))), 5) for tol in (0.01, 0.05)}
    row |= dict(conn=f"{abs(conn[:n + 1]).max():.2e}", t10rel=round(float(relative_window(t[:n + 1], ef, conn[:n + 1])), 5),
                half10rel=round(float(relative_window(t[::2], eh, conn[::2])), 5), kept=" ".join(map(str, kept)), file=name[18:], seconds=round(time.time() - start, 1))
    out.append(row)
    print(*row.values(), sep=", ", flush=True)
