"""The number of coefficients of separately evolved products c c after the coupling to a total angular momentum.

    python scripts/count_pair_blocks.py [--l-max L ...] [--n-r N ...]

The blocks B_{n L M}(t) of rlm3d/pair_blocks.py annihilate a proton and a neutron with spin up, with the angular momentum L M and the parity (-1)^L, at the radius r_n.
A term of rank r contains r operators c and r - 2 operators c^dag. The interaction is invariant under rotations. Therefore, the coefficients
of the 2 L + 1 components are determined by reduced coefficients, and their number for one block (n, L) is the number of multiplets with the angular momentum L
and the parity (-1)^L that can be formed from the r operators c and the r - 2 operators c^dag. The antisymmetry of identical nucleons is included.
For M and L only the terms that contribute to two protons and two neutrons are counted. For T every reduced coefficient of isospin zero contributes to them.
This is compared with the number of amplitudes of the state of four nucleons with S = 2, even parity, and the total angular momentum zero (scripts/count_four_nucleons.py).
The counts are exact, and no block is evolved. The rows are appended to data/explore_pair_blocks_coupled.csv.

symmetry   M: only M and the parity are conserved, as in rlm3d/pair_blocks.py. L: coupled to the total angular momentum.
           T: coupled to the total angular momentum and to the total isospin zero.
blocks     number of blocks, which are (n, L, M) for M and (n, L) for L and T
rank_r     number of coefficients of the rank r of all blocks. terms is the sum for r = 2, 3, and 4.
state      number of amplitudes of the state of four nucleons with the same symmetry
ratio      terms/state. ratio_3 is the same without the rank 4, and ratio_one is that of the block with L = 0 at one radius.
"""
import argparse
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from rlm3d.angular import orbitals  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402


def identical(n_r, l_max, k):
    """Number of states of k identical nucleons for each (M, parity)."""
    levels = [Counter({(0, 0): 1})] + [Counter() for _ in range(k)]
    for l, m in orbitals(l_max)*n_r:
        for j in range(k, 0, -1):
            for (M, s), x in list(levels[j - 1].items()):
                levels[j][M + m, s ^ l % 2] += x
    return levels[k]


def product(*parts):
    """Number of states of nucleons that are different, for each (M, parity). The numbers are symmetric in M."""
    out = Counter({(0, 0): 1})
    for q in parts:
        new = Counter()
        for (M, s), x in out.items():
            for (M2, s2), y in q.items():
                new[M + M2, s ^ s2] += x*y
        out = new
    return out


def rank_numbers(one, rank, t_z, most=2):
    """Number of terms with rank operators c for each (M, parity), where t_z = 0 or 1 is the isospin of the operator.

    Terms with more than most protons or more than most neutrons among the operators c are not counted.
    one[k] is the result of identical for k nucleons. An operator c^dag has the opposite M, which does not change the numbers.
    """
    out = Counter()
    for created in range(rank - 1):                          # number of protons that are created by the r - 2 operators c^dag
        protons = created + 1 + t_z
        neutrons = rank - protons
        if 0 <= neutrons <= most and protons <= most:
            out += product(one[created], one[rank - 2 - created], one[protons], one[neutrons])
    return out


def state_numbers(one, t_z):
    """Number of states of four nucleons for each (M, parity)."""
    return product(one[2 + t_z], one[2 - t_z])


def multiplets(x, L, parity):
    return x[L, parity] - x[L + 1, parity]


def count(n_r, l_max):
    """The rows for the three symmetries."""
    one = [identical(n_r, l_max, k) for k in range(5)]
    ranks = [[rank_numbers(one, r, 0)] + [rank_numbers(one, r, t, 4) for t in (0, 1)] for r in (2, 3, 4)]
    state = [state_numbers(one, t) for t in (0, 1)]
    all_l = range(2*l_max + 1)
    coupled = [[multiplets(x, 0, 0) for x in state], [[[multiplets(x, L, L % 2) for x in r] for L in all_l] for r in ranks]]
    rows = []
    for name in "MLT":
        if name == "M":
            total, size = state[0][0, 0], [[r[0][M, L % 2] for L in all_l for M in range(-L, L + 1)] for r in ranks]
        elif name == "L":
            total, size = coupled[0][0], [[x[0] for x in r] for r in coupled[1]]
        else:
            total, size = coupled[0][0] - coupled[0][1], [[x[1] - x[2] for x in r] for r in coupled[1]]
        n = [n_r*sum(x) for x in size]
        rows.append(dict(symmetry=name, blocks=n_r*len(size[0]), rank_2=n[0], rank_3=n[1], rank_4=n[2], terms=sum(n), state=total,
                         ratio=round(float(Fraction(sum(n), total)), 1), ratio_3=round(float(Fraction(n[0] + n[1], total)), 1),
                         ratio_one=round(float(Fraction(sum(x[0] for x in size), total)), 1)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--l-max", type=int, nargs="+", default=[0, 1, 2, 4])
    ap.add_argument("--n-r", type=int, nargs="+", default=[2, 3, 4, 5, 8, 12])
    args = ap.parse_args()
    out = ResultsFile(ROOT/"data/explore_pair_blocks_coupled.csv", ["l_max", "n_r", "symmetry"])
    for l_max in args.l_max:
        for n_r in args.n_r:
            for row in count(n_r, l_max):
                row = dict(l_max=l_max, n_r=n_r, **row)
                if not out.has(row):
                    out.append(row)
                print(*(f"{k} {v}" for k, v in row.items()), flush=True)
