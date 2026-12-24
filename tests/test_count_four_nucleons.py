"""The counts of the states of four nucleons are compared with an enumeration of the states in the Fock basis."""
import os
import sys
from collections import Counter
from itertools import combinations

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from count_four_nucleons import count, largest_l  # noqa: E402


def sector(modes, protons, neutrons):
    """Number of states with even parity for M = 0 and M = 1."""
    def states(n):
        return Counter((sum(m for _, _, m in c), sum(l for _, l, _ in c) % 2) for c in combinations(modes, n))
    x, y = states(protons), states(neutrons)
    return [sum(v*y[(M - m, q)] for (m, q), v in x.items()) for M in (0, 1)]


@pytest.mark.parametrize("a, n_r, l_max, cutoff", [(2.0, 2, 1, 0.0), (2.0, 3, 2, 0.0), (2.0, 3, 3, 0.5), (1.0, 2, 3, 0.0)])
def test_counts(a, n_r, l_max, cutoff):
    top = largest_l(a, n_r, l_max, cutoff)
    modes = [(n, l, m) for n, t in enumerate(top) for l in range(t + 1) for m in range(-l, l + 1)]
    c = count(top)
    two, three, four = (sector(modes, *x) for x in ((2, 2), (3, 1), (4, 0)))
    zero = [x[0] - x[1] for x in (two, three, four)]        # T_z = 0, 1, and 2
    assert c["modes"] == len(modes)
    assert c["fock"] == two[0]
    assert c["pairs"] == zero[0]
    assert c["isospin"] == zero[0] - zero[1]
    assert c["exchange"] == zero[0] - zero[1] + zero[2]
