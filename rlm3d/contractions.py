"""Products of normal-ordered operators with a fixed number of contractions, for the evolution of c(t) in separate_field.py.

An operator is a sum of terms x[K, M] c^dag_K c_M for sorted sets K and M of p and q modes, with <K| c^dag_K c_M |M> = 1. The sets are numbered in lexicographic order as in separate_field.Sectors. In the product
A B, a set J of n modes from M_A is contracted with the same modes of K_B. With c^dag_(M_A) = s c^dag_J c^dag_(M') and c^dag_(K_B) = s' c^dag_J c^dag_(K') the result is

    s s' (-1)^(|M'| |K'|) c^dag_(K_A) c^dag_(K') c_(M') c_(M_B).

The results are added to an array with one entry for each pair K, M that is allowed by the conserved quantum numbers (Pattern). The position in this array is known from K and M, so that no terms are
sorted. The quantum numbers are obtained from the terms of the Hamiltonian.

The commutator with n contractions contains the products A B and B A with n contractions each. For the commutator of the Hamiltonian with X the terms without a contraction cancel, so that only n = 1 and 2 are required. No matrix between
states with more nucleons than in the result is computed.
"""
from fractions import Fraction
from itertools import combinations
import math

import numba as nb
import numpy as np
import scipy.sparse as sp


def tables(n_modes, k_max):
    """Binomial coefficients for the numbers of the sets."""
    return np.array([[math.comb(n, k) for k in range(k_max + 1)] for n in range(n_modes + 1)], dtype=np.int64)


@nb.njit(cache=True)
def _rank(s, k, n_modes, binom):
    """Position of the sorted set s of k modes in lexicographic order."""
    out = binom[n_modes, k] - 1
    for i in range(k):
        out -= binom[n_modes - 1 - s[i], k - i]
    return out


@nb.njit(cache=True)
def _merge(a, na, b, nb_, out):
    """Sorted union of a and b and the sign of c^dag_a c^dag_b = sign c^dag_out, or 0 if a mode is in both."""
    i = j = k = swaps = 0
    while i < na or j < nb_:
        if j == nb_ or (i < na and a[i] < b[j]):
            out[k] = a[i]
            i += 1
        else:
            if i < na and a[i] == b[j]:
                return 0
            out[k] = b[j]
            swaps += na - i
            j += 1
        k += 1
    return 1 - 2*(swaps & 1)


@nb.njit(cache=True, nogil=True)
def _contract(own, other, val, subsets, first, rest, partner, coef, x_left, n, n_modes, binom, factor, start, column, out):
    """Loop over the terms of X. own is the set of X that is contracted, and rest and partner are the sets of the other operator, sorted by J with the limits first."""
    k, kr = own.shape[1], own.shape[1] - n
    J, left = np.empty(max(n, 1), np.int64), np.empty(max(kr, 1), np.int64)
    a, b = np.empty(16, np.int64), np.empty(16, np.int64)
    nr, npart, nother = rest.shape[1], partner.shape[1], other.shape[1]
    odd = (nr*kr) & 1
    for t in range(len(val)):
        if val[t] == 0:
            continue
        for s in range(len(subsets)):
            x = y = parity = 0
            for i in range(k):
                if x < n and subsets[s, x] == i:
                    J[x] = own[t, i]
                    parity += i - x
                    x += 1
                else:
                    left[y] = own[t, i]
                    y += 1
            j = _rank(J, n, n_modes, binom)
            sign = 1 - 2*((parity + odd) & 1)
            for u in range(first[j], first[j + 1]):
                if x_left:              # X B with own = M_X, other = K_X, rest = K', partner = M_B
                    s1 = _merge(other[t], nother, rest[u], nr, a)
                    if s1 == 0:
                        continue
                    s2 = _merge(partner[u], npart, left, kr, b)
                    if s2 == 0:
                        continue
                    na, n_b = nother + nr, npart + kr
                else:                   # A X with own = K_X, other = M_X, rest = M', partner = K_A
                    s1 = _merge(partner[u], npart, left, kr, a)
                    if s1 == 0:
                        continue
                    s2 = _merge(other[t], nother, rest[u], nr, b)
                    if s2 == 0:
                        continue
                    na, n_b = npart + kr, nother + nr
                out[start[_rank(a, na, n_modes, binom)] + column[_rank(b, n_b, n_modes, binom)]] += sign*s1*s2*factor*val[t]*coef[u]


class Fixed:
    """An operator A that is multiplied with other operators, with its terms sorted by the contracted modes."""

    def __init__(self, space, p, q, matrix):
        self.space, self.p, self.q = space, p, q
        m = sp.coo_matrix(matrix)
        self.K, self.M, self.v = space.sets[p][m.row], space.sets[q][m.col], m.data.astype(complex)
        self._index = {}

    def index(self, n, creators):
        """For every set J of n modes in K (creators) or M, the remaining modes, the other set, and the coefficient with the sign."""
        key = n, creators
        if key not in self._index:
            own, other = (self.K, self.M) if creators else (self.M, self.K)
            number, rest, partner, coef = [], [], [], []
            for pos in combinations(range(own.shape[1]), n):
                number.append(self.space.rank(own[:, list(pos)]))
                rest.append(own[:, [i for i in range(own.shape[1]) if i not in pos]])
                partner.append(other)
                coef.append(self.v*(-1)**(sum(pos) - n*(n - 1)//2))
            number = np.concatenate(number)
            order = np.argsort(number, kind="stable")
            first = np.searchsorted(number[order], np.arange(math.comb(self.space.n_modes, n) + 1))
            self._index[key] = (first, *(np.ascontiguousarray(np.concatenate(x)[order]) for x in (rest, partner, coef)))
        return self._index[key]


class Pattern:
    """The allowed columns of every row for the tensors with p operators c^dag, q operators c, and the charge of the operator."""

    def __init__(self, space, p, q, charge):
        self.shape = space.dim[p], space.dim[q]
        if charge is None:              # all pairs K, M
            self.start = np.arange(self.shape[0] + 1)*self.shape[1]
            self.column = np.arange(self.shape[1])
            self.indices = np.tile(self.column, self.shape[0])
            return
        value, group = np.unique(space.charge[q], return_inverse=True)
        order = np.argsort(group, kind="stable")
        first = np.searchsorted(group[order], np.arange(len(value) + 1))
        self.column = np.empty(self.shape[1], np.int64)
        self.column[order] = np.arange(self.shape[1]) - first[group[order]]
        want = space.charge[p] + charge
        g = np.minimum(np.searchsorted(value, want), len(value) - 1)
        size = np.where(value[g] == want, first[g + 1] - first[g], 0)
        self.start = np.concatenate([[0], np.cumsum(size)])
        self.indices = order[np.arange(self.start[-1]) + np.repeat(first[g] - self.start[:-1], size)]

    def matrix(self, values):
        return sp.csr_matrix((values, self.indices, self.start), shape=self.shape)


class Space:
    """The sets of up to k_max modes in lexicographic order, and the additive quantum numbers that are conserved by the terms of the Hamiltonian."""

    def __init__(self, n_modes, k_max, terms=()):
        self.n_modes, self.binom = n_modes, tables(n_modes, 16)
        self.sets = [np.array(list(combinations(range(n_modes), k)), dtype=np.int64).reshape(math.comb(n_modes, k), k) for k in range(k_max + 1)]
        self.dim = [len(x) for x in self.sets]
        self.mode_charge = self._charges(terms)
        self.charge = [self.mode_charge[x].sum(axis=1) for x in self.sets]
        self._patterns = {}

    def _charges(self, terms):
        """One integer for every mode, which is conserved by all terms. It is a random combination of all additive conserved numbers.

        The conserved numbers q have a sum of zero for the modes of c^dag minus those of c in every term. They are the null space of the matrix of these differences, and integer vectors of the null space are obtained
        from its reduced row echelon form, which contains only small integers for the quantum numbers of a nucleon.
        """
        rows = set()
        for t in terms:
            x = [0]*self.n_modes
            for j in t.cre:
                x[j] += 1
            for j in t.ann:
                x[j] -= 1
            if any(x):
                rows.add(tuple(x))
        pivots, reduced = [], []
        for x in sorted(rows):
            x = [Fraction(v) for v in x]
            for p, y in zip(pivots, reduced):
                if x[p]:
                    x = [a - x[p]*b for a, b in zip(x, y)]
            p = next((i for i, v in enumerate(x) if v), None)
            if p is not None:
                x = [a/x[p] for a in x]
                reduced = [[a - y[p]*b for a, b in zip(y, x)] if y[p] else y for y in reduced]
                pivots.append(p)
                reduced.append(x)
        free = [j for j in range(self.n_modes) if j not in pivots]
        rng, out = np.random.default_rng(0), [Fraction(0)]*self.n_modes
        for j in free:
            w = int(rng.integers(1, 2**30))
            out[j] += w
            for p, y in zip(pivots, reduced):
                out[p] -= w*y[j]
        scale = math.lcm(*(v.denominator for v in out))
        out = [int(v*scale) for v in out]
        if max(abs(v) for v in out) >= 2**58:
            raise ValueError("the quantum numbers do not fit in an integer")
        return np.array(out, dtype=np.int64)

    def rank(self, sets):
        k = sets.shape[1]
        out = np.full(len(sets), self.binom[self.n_modes, k] - 1)
        for i in range(k):
            out -= self.binom[self.n_modes - 1 - sets[:, i], k - i]
        return out

    def charge_of(self, tensors):
        """The common charge of the matrices x_r[K, M] for r = 1, 2, ... in a dictionary, or None if there are different ones."""
        q = set()
        for r, x in tensors.items():
            m = sp.coo_matrix(x)
            keep = m.data != 0
            q |= set(np.unique(self.charge[r][m.col[keep]] - self.charge[r - 1][m.row[keep]]).tolist())
        return q.pop() if len(q) == 1 else None

    def pattern(self, p, q, charge):
        key = p, q, charge
        if key not in self._patterns:
            self._patterns[key] = Pattern(self, p, q, charge)
        return self._patterns[key]

    def add_commutator(self, a, p, q, x, n, factor, pattern, out):
        """Add factor times the terms of [A, X] with n contractions to the values out of a pattern, for A = a (Fixed) and the matrix x with p operators c^dag and q operators c."""
        m = sp.coo_matrix(x)
        K, M, v = self.sets[p][m.row], self.sets[q][m.col], m.data.astype(complex)
        for x_left, own, other, possible in ((False, K, M, min(a.q, p) >= n), (True, M, K, min(a.p, q) >= n)):
            if possible and len(v) and len(a.v):
                first, rest, partner, coef = a.index(n, x_left)
                subsets = np.array(list(combinations(range(own.shape[1]), n)), dtype=np.int64).reshape(-1, n)
                _contract(own, other, v, subsets, first, rest, partner, coef, x_left, n, self.n_modes, self.binom, complex(-factor if x_left else factor), pattern.start, pattern.column, out)
