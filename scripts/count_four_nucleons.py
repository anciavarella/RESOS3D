"""The number of amplitudes of four nucleons with S = 2, T = 0, total orbital angular momentum zero, and even parity.

    python scripts/count_four_nucleons.py [--a A_FM] [--l-max L ...] [--wall W ...] [--cutoff LAMBDA]

The state of two deuterons with S = 2 contains two protons and two neutrons with spin up. The states are counted
with the traces of the permutations of the nucleons in the space of one nucleon, and no basis is constructed.
The counts are exact. The columns of data/explore_dd_count.csv are

cutoff      the angular momenta are restricted to l <= min(l_max, cutoff*r), and 0 denotes no restriction
modes       number of modes (r, l, m) of one nucleon
all         amplitudes without the antisymmetry, as stored in rlm3d/exact3b.py for three nucleons
pairs       amplitudes with the antisymmetry of the two protons and of the two neutrons
exchange    pairs with the symmetry under the exchange of the protons and the neutrons, which contains T = 0 and T = 2
isospin     independent amplitudes with T = 0
fock        amplitudes with M = 0 of the state of <0| O(t) in the basis of rlm3d/prop_numba.py, without the coupling
gb_exchange memory in GB of three real vectors in double precision with the number of amplitudes "exchange"
"""
import argparse
import csv
import os

import numpy as np


def traces(l_of_r, k):
    """Trace of the cyclic permutation of k nucleons, weighted with the parity (+1 and -1) and with q^M.

    The rows are the two values of the parity, and the columns are M = -k l_max to k l_max."""
    top = max(l_of_r)
    out = np.zeros((2, 2*k*top + 1), dtype=object)
    for l in l_of_r:
        for j in range(l + 1):
            for m in range(-j, j + 1):
                out[0, k*(m + top)] += 1
                out[1, k*(m + top)] += (-1)**(k*j)
    return out


def product(*factors):
    """Number of states with even parity and M = 0, and with M = 1, for a product of traces."""
    values = []
    for parity in range(2):
        x = np.array([1], dtype=object)
        for f in factors:
            x = np.convolve(x, f[parity])
        c = len(x)//2
        values.append([x[c], x[c + 1] if c + 1 < len(x) else 0])
    return [(values[0][i] + values[1][i])//2 if (values[0][i] + values[1][i]) % 2 == 0 else
            (values[0][i] + values[1][i])/2 for i in range(2)]


def count(l_of_r):
    """Numbers of amplitudes for the largest angular momentum l_of_r at each radius."""
    p = {k: traces(l_of_r, k) for k in (1, 2, 3, 4)}
    t = {"e": product(p[1], p[1], p[1], p[1]), "2": product(p[2], p[1], p[1]), "22": product(p[2], p[2]),
         "3": product(p[3], p[1]), "4": product(p[4])}
    zero = {k: v[0] - v[1] for k, v in t.items()}       # states with total angular momentum zero

    def divide(x, n):
        assert x == int(x) and int(x) % n == 0
        return int(x)//n
    return dict(modes=sum((l + 1)**2 for l in l_of_r), all=int(zero["e"]),
                pairs=divide(zero["e"] - 2*zero["2"] + zero["22"], 4),
                exchange=divide(zero["e"] - 2*zero["2"] + 3*zero["22"] - 2*zero["4"], 8),
                isospin=divide(2*zero["e"] + 6*zero["22"] - 8*zero["3"], 24),
                fock=divide(t["e"][0] - 2*t["2"][0] + t["22"][0], 4))


def largest_l(a, n_r, l_max, cutoff=0.0):
    return [min(l_max, int(cutoff*a*n + 1e-9)) if cutoff else l_max for n in range(1, n_r + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--l-max", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    ap.add_argument("--wall", type=float, nargs="+", default=[10, 12, 14, 16, 18, 24])
    ap.add_argument("--cutoff", type=float, default=0.0)
    args = ap.parse_args()
    path = os.path.join(os.path.dirname(__file__), "..", "data", "explore_dd_count.csv")
    names = "a l_max wall cutoff modes all pairs exchange isospin fock gb_exchange".split()
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, names)
        if new:
            w.writeheader()
        for l_max in args.l_max:
            for wall in args.wall:
                c = count(largest_l(args.a, round(wall/args.a), l_max, args.cutoff))
                row = dict(a=args.a, l_max=l_max, wall=wall, cutoff=args.cutoff, **c,
                           gb_exchange=round(3*8*c["exchange"]/1e9, 3))
                w.writerow(row)
                print(*row.values())


if __name__ == "__main__":
    main()
