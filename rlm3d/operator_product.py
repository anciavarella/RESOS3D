"""Vacuum matrix elements <0| c_1(t) ... c_A(t) O^dag |0> of separately evolved operators without the state of A nucleons at the time t.

The operators c_1(t) ... c_j(t) are applied to <0|, which gives a bra with j nucleons, and c_A(t) ... c_(j+1)(t) are applied to O^dag |0>, which gives a ket with
j nucleons. The matrix element is the product of both. This is exact for the given operators. The bra has at most as many amplitudes as a state of j nucleons with fixed quantum
numbers. The source O^dag |0> is a determinant with few amplitudes, and every operator with the rank r removes r nucleons and adds r - 1 nucleons in other modes. After k operators with r <= R, the ket
therefore contains at most k (R - 1) nucleons outside the modes of the source.

A state is stored as the sorted sets of modes (array with one row for each state) and the amplitudes, without an enumeration of the space. The operators are the tensors x_r[K, M] of
separate_field.py, and the conventions for the signs are the same.

The function sector_hamiltonian gives the exact reference. The function connected gives an approximation for a source of several groups of nucleons (for example pairs). The correlator is expanded in the connected parts of the groups, and
those of more than a given number of groups are omitted. Only the correlators of a few groups are then required.
"""
from itertools import combinations

import numpy as np
from scipy.interpolate import CubicSpline
import scipy.sparse as sp


class State:
    """Amplitudes of the sets of modes in the rows of sets, for n = sets.shape[1] nucleons."""

    def __init__(self, sets, values):
        self.sets, self.values = np.asarray(sets, dtype=np.int64), np.asarray(values, dtype=complex)

    @property
    def n(self):
        return self.sets.shape[1]

    def __len__(self):
        return len(self.values)


def vacuum():
    return State(np.zeros((1, 0)), [1.0])


def keys(sets, n_modes):
    """A different integer for every sorted set of n modes."""
    if n_modes**sets.shape[1] >= 2**63:
        raise ValueError("the sets of modes do not fit in an integer")
    out = np.zeros(len(sets), np.int64)
    for j in range(sets.shape[1]):
        out = out*n_modes + sets[:, j]
    return out


def collect(sets, values, n_modes, cut=0.0):
    """The state with equal sets added, without amplitudes of a magnitude of at most cut."""
    k = keys(sets, n_modes)
    _, first, inverse = np.unique(k, return_index=True, return_inverse=True)
    total = np.bincount(inverse, values.real, len(first)) + 1j*np.bincount(inverse, values.imag, len(first))
    keep = np.abs(total) > cut
    return State(sets[first[keep]], total[keep])


class Operator:
    """The tensors {r: x_r} of one operator c(t) as lists of the sets K and M with the coefficients."""

    def __init__(self, sectors, x):
        self.n_modes, self.removed = sectors.n_modes, 1
        self.terms = {}
        for r, v in x.items():
            v = sp.coo_matrix(v)
            keep = v.data != 0
            if keep.any():
                K, M = (np.array(sectors.sets[k], dtype=np.int64).reshape(sectors.dim[k], k) for k in (r - 1, r))
                i, a = np.unique(v.row[keep], return_inverse=True)
                j, b = np.unique(v.col[keep], return_inverse=True)
                self.terms[r] = K[i], M[j], sp.csr_matrix((v.data[keep], (a, b)), shape=(len(i), len(j)))

    @classmethod
    def from_bra(cls, psi, n_modes):
        """The operator sum_M psi_M c_M without operators c^dag, which gives psi on the vacuum."""
        self = cls.__new__(cls)
        self.n_modes, self.removed = n_modes, psi.n
        self.terms = {psi.n: (np.zeros((1, 0), np.int64), psi.sets, sp.csr_matrix(psi.values[None, :]))}
        return self

    def on_bra(self, psi, cut=0.0):
        """<psi| c(t)."""
        return self._apply(psi, [(K, M, x) for K, M, x in self.terms.values()], psi.n + self.removed, cut)

    def on_ket(self, phi, cut=0.0):
        """c(t) |phi>."""
        return self._apply(phi, [(M, K, x.T.tocsr()) for K, M, x in self.terms.values()], phi.n - self.removed, cut)

    def _apply(self, psi, terms, n, cut):
        sets, values = [np.zeros((0, n), np.int64)], [np.zeros(0, complex)]
        for old, new, x in terms:
            if old.shape[1] > psi.n:
                continue
            rest, a = _split(psi, old, self.n_modes)
            b = (a @ x).tocoo()
            s, v = _join(rest[b.row], new[b.col], b.data)
            part = collect(s, v, self.n_modes)
            sets.append(part.sets)
            values.append(part.values)
        return collect(np.concatenate(sets), np.concatenate(values), self.n_modes, cut)


def _split(psi, sets, n_modes):
    """The sets rest and the matrix a[rest, K] with |psi> = sum a[rest, K] c^dag_K |rest> for each K in sets."""
    k, n = sets.shape[1], psi.n
    order = np.argsort(keys(sets, n_modes))
    table = keys(sets, n_modes)[order]
    rests, column, data = [], [], []
    for pos in combinations(range(n), k):
        q = keys(psi.sets[:, list(pos)], n_modes)
        i = np.minimum(np.searchsorted(table, q), len(table) - 1)
        hit = np.flatnonzero(table[i] == q)
        rests.append(psi.sets[hit][:, [j for j in range(n) if j not in pos]])
        column.append(order[i[hit]])
        data.append(psi.values[hit]*(-1)**(sum(pos) - k*(k - 1)//2))
    rest = np.concatenate(rests)
    _, first, row = np.unique(keys(rest, n_modes), return_index=True, return_inverse=True)
    return rest[first], sp.csr_matrix((np.concatenate(data), (row, np.concatenate(column))), shape=(len(first), len(sets)))


def _join(rest, new, values):
    """The sets rest + new and the amplitudes of c^dag_new |rest>, without the terms with equal modes."""
    s = np.concatenate([new, rest], axis=1)
    order = np.argsort(s, axis=1, kind="stable")
    s = np.take_along_axis(s, order, axis=1)
    odd = np.zeros(len(s), np.int64)
    for i in range(new.shape[1]):               # number of modes of rest below each mode of new
        odd += np.sum(rest < new[:, i:i + 1], axis=1)
    keep = np.all(s[:, 1:] != s[:, :-1], axis=1)
    return s[keep], (values*(-1.0)**odd)[keep]


def apply_hamiltonian(terms, state, n_modes):
    """H |state> for a list of terms of the Hamiltonian."""
    x = {}
    for t in terms:
        for K, M in ((t.cre, t.ann),) if t.diagonal else ((t.cre, t.ann), (t.ann, t.cre)):
            x.setdefault(len(M), []).append((K, M, t.coef))
    H = Operator.__new__(Operator)
    H.n_modes, H.removed, H.terms = n_modes, 0, {}
    for k, y in x.items():
        (K, i), (M, j) = (np.unique(np.array([z[m] for z in y]), axis=0, return_inverse=True) for m in (0, 1))
        H.terms[k] = K, M, sp.csr_matrix(([z[2] for z in y], (i.ravel(), j.ravel())), shape=(len(K), len(M)))
    return H.on_ket(state)


def residual(times, c, c_h):
    """Estimate of the error of the correlator without an exact reference.

    c is <0| O(t) O^dag |0> and c_h is <0| O(t) H O^dag |0>, both with the truncated operators, at uniformly spaced times that start at zero. Without a truncation i dc/dt = c_h. The result is the integral of the magnitude of
    i dc/dt - c_h from zero to t. The phase exp(-i E t) with the energy E = c_h(0)/c(0) of the source is separated from c, and the derivative of the remaining factor is obtained from a cubic spline with the
    derivative zero at t = 0, which is exact. It is not a bound, since only the component of the residual along the source is included.
    """
    phase, energy = np.exp(-1j*(c_h[0]/c[0]).real*times), (c_h[0]/c[0]).real
    f = CubicSpline(times, c/phase, bc_type=((1, 0.0), "not-a-knot"))
    rest = np.abs(1j*phase*f.derivative()(times) + energy*c - c_h)
    return np.concatenate([[0], np.cumsum((rest[1:] + rest[:-1])/2*np.diff(times))])


def product_bra(operators, cut=0.0):
    """<0| X_1 X_2 ... for a list of operators."""
    psi = vacuum()
    for x in operators:
        psi = x.on_bra(psi, cut)
    return psi


def overlap(a, b, n_modes):
    """sum_K a_K b_K without a complex conjugation."""
    _, i, j = np.intersect1d(keys(a.sets, n_modes), keys(b.sets, n_modes), assume_unique=True, return_indices=True)
    return complex(a.values[i] @ b.values[j])


def matrix_element(operators, source, left=None, cut=0.0, sizes=None):
    """<0| X_1 ... X_A O^dag |0>, where source is the state O^dag |0>, given as <0| O with real amplitudes.

    left is the number of operators that are applied to the vacuum, and it is A/2 rounded up by default. The numbers of amplitudes of all bras and kets are appended to sizes.
    """
    A = len(operators)
    left = (A + 1)//2 if left is None else left
    phi, psi = source, vacuum()
    for x in operators[:left]:
        psi = x.on_bra(psi, cut)
        if sizes is not None:
            sizes.append((psi.n, len(psi)))
    for x in operators[left:][::-1]:
        phi = x.on_ket(phi, cut)
        if sizes is not None:
            sizes.append((phi.n, len(phi)))
    return overlap(psi, phi, operators[0].n_modes)


def sector_hamiltonian(terms, source, n_modes):
    """The sets of modes that are connected to the source by the Hamiltonian, and the Hamiltonian between them as a real sparse matrix.

    This is the exact reference for the product of the operators. Only the states with the quantum numbers of the source are enumerated.
    """
    by_size = {}
    for t in terms:
        for K, M in ((t.cre, t.ann),) if t.diagonal else ((t.cre, t.ann), (t.ann, t.cre)):
            by_size.setdefault(len(M), []).append((M, K, t.coef))
    moves = []
    for k, x in by_size.items():
        old, i = np.unique(np.array([y[0] for y in x]), axis=0, return_inverse=True)
        new, j = np.unique(np.array([y[1] for y in x]), axis=0, return_inverse=True)
        moves.append((k, old, new, sp.csr_matrix((np.array([y[2] for y in x]), (i.ravel(), j.ravel())), shape=(len(old), len(new)))))
    known, front, parts = source.sets, source.sets, []
    while len(front):
        found = []
        for k, old, new, x in moves:
            table = keys(old, n_modes)              # sorted, since the sets are in lexicographic order
            for pos in combinations(range(front.shape[1]), k):
                q = keys(front[:, list(pos)], n_modes)
                i = np.minimum(np.searchsorted(table, q), len(table) - 1)
                hit = np.flatnonzero(table[i] == q)
                b = x[i[hit]].tocoo()
                rest = front[:, [m for m in range(front.shape[1]) if m not in pos]][hit]
                numbers = np.arange(len(b.row))
                sets, values = _join(rest[b.row], new[b.col], b.data*(-1)**(sum(pos) - k*(k - 1)//2))
                keep = _join(rest[b.row], new[b.col], numbers + 1.0)[1]
                parts.append((keys(front, n_modes)[hit][b.row[np.abs(keep).astype(int) - 1]], keys(sets, n_modes), values))
                found.append(sets)
        found = np.unique(np.concatenate(found), axis=0)
        front = found[~np.isin(keys(found, n_modes), keys(known, n_modes))]
        known = np.concatenate([known, front])
    known = known[np.argsort(keys(known, n_modes))]
    table = keys(known, n_modes)
    col, row, val = (np.concatenate(x) for x in zip(*parts))
    return known, sp.csr_matrix((val, (np.searchsorted(table, row), np.searchsorted(table, col))), shape=(len(table),)*2)


def connected(correlators, n_groups, largest):
    """The correlator of n_groups groups from those of the subsets with up to largest groups.

    correlators is a dictionary with the sorted tuples of groups as keys. The connected part K of a set of groups is defined by C(S) = sum over the partitions of S
    of the product of K, and K = 0 for more than largest groups.
    """
    K = {}

    def total(groups):
        """Sum over the partitions of groups with the known connected parts."""
        if not groups:
            return 1.0
        first, others = groups[0], groups[1:]
        out = 0.0
        for k in range(min(largest, len(groups))):
            for more in combinations(others, k):
                part = (first,) + more
                if part in K:
                    out = out + K[part]*total(tuple(g for g in others if g not in more))
        return out

    for k in range(1, largest + 1):
        for part in combinations(range(n_groups), k):
            K[part] = correlators[part] - total(part)
    return total(tuple(range(n_groups)))


