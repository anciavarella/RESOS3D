"""The counts of the coefficients of the blocks are compared with an enumeration, with the matrix of L_+, and with the evolved blocks."""
import os
import sys
from itertools import combinations, product

import numpy as np
import pytest

from rlm3d.angular import orbitals
from rlm3d.basis import Params
from rlm3d.pair_blocks import PairBlocks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from count_four_nucleons import count as count_states, largest_l  # noqa: E402
from count_pair_blocks import count, identical, multiplets, rank_numbers  # noqa: E402


@pytest.mark.parametrize("n_r, l_max", [(2, 0), (5, 1), (3, 2)])
def test_states_of_four_nucleons(n_r, l_max):
    c = count_states(largest_l(2.0, n_r, l_max))
    assert [r["state"] for r in count(n_r, l_max)] == [c["fock"], c["pairs"], c["isospin"]]


def highest_weights(n_r, l_max, sets, L):
    """Number of multiplets with angular momentum L and parity (-1)^L from the kernel of L_+, for sets of identical nucleons."""
    modes = [(n, l, m) for n in range(n_r) for l, m in orbitals(l_max)]
    index = {x: i for i, x in enumerate(modes)}
    states = [s for s in product(*(combinations(range(len(modes)), k) for k in sets))
              if sum(modes[i][1] for c in s for i in c) % 2 == L % 2]
    sums = [sum(modes[i][2] for c in s for i in c) for s in states]
    low, high = ({s: k for k, s in enumerate(s for s, M in zip(states, sums) if M == x)} for x in (L, L + 1))
    A = np.zeros((len(high), len(low)))
    for s, q in low.items():
        for a, c in enumerate(s):
            for i in c:
                n, l, m = modes[i]
                j = index.get((n, l, m + 1))
                if m == l or j in c:
                    continue
                new = [j if x == i else x for x in c]
                sign = (-1)**sum(x > y for x, y in combinations(new, 2))
                A[high[(*s[:a], tuple(sorted(new)), *s[a + 1:])], q] += sign*np.sqrt(l*(l + 1) - m*(m + 1))
    return len(low) - (np.linalg.matrix_rank(A) if A.size else 0)


@pytest.mark.parametrize("n_r, l_max", [(2, 1), (1, 2)])
def test_multiplets_against_the_raising_operator(n_r, l_max):
    one = [identical(n_r, l_max, k) for k in range(5)]
    for L in range(2*l_max + 1):
        assert multiplets(rank_numbers(one, 2, 0), L, L % 2) == highest_weights(n_r, l_max, (1, 1), L)
        assert multiplets(rank_numbers(one, 3, 0), L, L % 2) == 2*highest_weights(n_r, l_max, (1, 2, 1), L)
    one = [identical(1, 1, k) for k in range(5)]
    for L in range(3):
        assert multiplets(rank_numbers(one, 4, 0), L, L % 2) == highest_weights(1, 1, (1, 1, 2, 2), L)


@pytest.mark.parametrize("n_r", [2, 3])
def test_isospin_zero(n_r):
    """The coefficients with isospin zero from the kernel of T_+ for l_max = 0, where the angular momentum is zero."""
    modes = [(n, t) for n in range(n_r) for t in (0, 1)]              # t = 1 for a proton
    for r in (2, 3, 4):
        # the operators c^dag are replaced by particles with the opposite isospin, which are distinguished from the operators c
        states = [s for s in product(combinations(range(2*n_r), r - 2), combinations(range(2*n_r), r))]
        twice = [sum(2*modes[i][1] - 1 for c in s for i in c) for s in states]
        low, high = ({s: k for k, s in enumerate(s for s, T in zip(states, twice) if T == x)} for x in (0, 2))
        A = np.zeros((len(high), len(low)))
        for s, q in low.items():
            for a, c in enumerate(s):
                for i in c:
                    if modes[i][1] or i + 1 in c:
                        continue
                    new = tuple(i + 1 if x == i else x for x in c)      # the order does not change
                    A[high[(*s[:a], new, *s[a + 1:])], q] += 1
        zero = len(low) - (np.linalg.matrix_rank(A) if A.size else 0)
        assert count(n_r, 0)[2][f"rank_{r}"] == n_r*zero


@pytest.mark.parametrize("n_r, l_max", [(3, 0), (2, 1)])
def test_nonzero_coefficients_of_the_evolved_blocks(n_r, l_max):
    """All coefficients that are counted with the conservation of M and the parity are nonzero for l_max = 0.

    For l_max = 1 some of them are zero, since the states of the nucleons do not contain the angular momentum of the block."""
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    B = PairBlocks(p, np.tile(-np.linspace(900, 1500, n_r), (l_max + 1, 1)))
    found = np.zeros(3, int)
    for q in range(len(B.labels)):
        R = B.coefficients(B.prepare(q), 0.3)
        found += [np.count_nonzero(np.abs(x) > 1e-12) for x in (R[0], np.r_[R[1].ravel(), R[2].ravel()], R[3])]
    want = np.array([count(n_r, l_max)[0][f"rank_{r}"] for r in (2, 3, 4)])
    assert (found == want).all() if l_max == 0 else (found <= want).all() and (found > 0.8*want).all()
