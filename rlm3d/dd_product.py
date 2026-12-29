"""The bra <0| X_1 X_2 X_3 X_4 of four separately evolved operators c(t) as amplitudes with total momentum zero, for all final states at the same time (DD_SCATTERING_PLAN.md).

An operator X = sum x_r[K, M] c^dag_K c_M of separate_sparse.py acts on the amplitudes B(m_1, ..., m_k) = <0| ... c^dag_{m_1} ... c^dag_{m_k} |0> of k nucleons as

    B'(m) = sum_S sign(S) sum_K x_r[K, m_S] B(K, m_rest),

where S runs over the sets of r of the k + 1 modes, and sign(S) is the sign of the permutation that moves them to the front. The amplitudes are stored as one dense array of the sites for each set of components. The last operator is
summed over all translations without the amplitudes of four nucleons at all positions, so that only L^9 elements are stored for each component of dd_exact.py. The products of rank 3 are used in the form of a list.
"""
import itertools

import numpy as np
from numba import njit

from .dd_channels import COMPONENTS, differences


@njit(cache=True)
def _split(keys, bits, rank):
    """The modes of the products with the given rank as [product, K and M]."""
    n = 0
    for k in keys:
        n += k >> (2*rank - 1)*bits == rank
    out, which = np.empty((n, 2*rank - 1), np.int64), np.empty(n, np.int64)
    n, mask = 0, (1 << bits) - 1
    for e in range(len(keys)):
        k = keys[e]
        if k >> (2*rank - 1)*bits == rank:
            for i in range(2*rank - 2, -1, -1):
                out[n, i] = k & mask
                k >>= bits
            which[n] = e
            n += 1
    return out, which


def _sign(perm):
    return (-1)**sum(a > b for a, b in itertools.combinations(perm, 2))


class Operator:
    """The tensors of one operator, grouped by the components of K and M in increasing order of the modes."""

    def __init__(self, op, bits, n_sites, rank):
        self.one, self.two, self.three = {}, {}, {}
        for r in range(1, rank + 1):
            modes, which = _split(op[0], bits, r)
            x, site, spin = op[1][which], modes >> 2, modes & 3
            code = np.zeros(len(x), np.int64)
            for i in range(2*r - 1):
                code = 4*code + spin[:, i]
            for c in np.unique(code):
                use = code == c
                s, comp = site[use].T, tuple(int(c) >> 2*(2*r - 2 - i) & 3 for i in range(2*r - 1))
                if r == 1:
                    self.one.setdefault(comp[0], np.zeros(n_sites, complex))[s[0]] = x[use]
                elif r == 2:        # both orders of the two operators c
                    k, a, b = comp
                    self.two.setdefault((k, a, b), np.zeros((n_sites,)*3, complex))[s[0], s[1], s[2]] = x[use]
                    self.two.setdefault((k, b, a), np.zeros((n_sites,)*3, complex))[s[0], s[2], s[1]] = -x[use]
                else:
                    self.three.setdefault((comp[:2], tuple(sorted(comp[2:]))), []).append((comp, s, x[use]))


class Bra:
    """Antisymmetric amplitudes of k nucleons, with one array for each set of components in increasing order."""

    def __init__(self, arrays, k):
        self.arrays, self.k = arrays, k

    def get(self, comp):
        """The array for the components in any order, or None."""
        order = sorted(range(self.k), key=lambda i: comp[i])
        x = self.arrays.get(tuple(comp[i] for i in order))
        if x is None:
            return None
        inverse = np.argsort(order)
        return _sign(order)*x.transpose(*inverse)


def _subsets(comp, r):
    """The sets of r positions, with one representative of those that are equal for equal components, its sign, and the number of equal sets."""
    out = {}
    for s in itertools.combinations(range(len(comp)), r):
        rest = tuple(i for i in range(len(comp)) if i not in s)
        key = tuple(comp[i] for i in s), tuple(comp[i] for i in rest)
        if key in out:
            out[key][-1] += 1
        else:
            out[key] = [s, rest, _sign(s + rest), 1]
    return out


@njit(cache=True)
def _spread(out, s, x, B, sign):
    """out[M1, M2, M3] += x B[K1, K2] for the operator with three c on two nucleons."""
    for e in range(len(x)):
        out[s[2, e], s[3, e], s[4, e]] += sign*x[e]*B[s[0, e], s[1, e]]


def extend(bra, X, components):
    """The Bra with one more operator, for k <= 2. components are the sets that are computed."""
    out, k = {}, bra.k + 1
    for comp in components:
        total = None
        for r in range(1, k + 1):
            for s in itertools.combinations(range(k), r):
                rest = tuple(i for i in range(k) if i not in s)
                sign, a, b = _sign(s + rest), tuple(comp[i] for i in s), tuple(comp[i] for i in rest)
                if r == 1:
                    B = bra.get(b)
                    if B is None or a[0] not in X.one:
                        continue
                    y = np.multiply.outer(X.one[a[0]], B)
                elif r == 2:
                    y = 0
                    for q in range(4):
                        B = bra.get((q,) + b)
                        if B is not None and (q,) + a in X.two:
                            y = y + np.tensordot(X.two[(q,) + a], B, axes=(0, 0))
                    if np.isscalar(y):
                        continue
                else:
                    y = np.zeros(bra_shape(bra)*3, complex)
                    for (K, M), parts in X.three.items():
                        B = bra.get(K)
                        if M != tuple(sorted(a)) or B is None:
                            continue
                        for c, t, x in parts:
                            for perm in itertools.permutations(range(3)):       # position of each operator c in a
                                if tuple(c[2 + i] for i in perm) == a:
                                    _spread(y, t[[0, 1] + [2 + i for i in perm]], x, np.ascontiguousarray(B), _sign(perm))
                y = sign*np.transpose(y, np.argsort(s + rest))
                total = y if total is None else total + y
        if total is not None:
            out[comp] = total
    return Bra(out, k)


def bra_shape(bra):
    return next(iter(bra.arrays.values())).shape[:1]


@njit(cache=True)
def _last_one(out, x, B, D, plus):
    """out[u; v, w] += sum_t x[t] B[t + u, t + v, t + w] for positions relative to that of the operator."""
    N = len(x)
    for t in range(N):
        g = plus[t]
        for u in range(N):
            for v in range(N):
                for w in range(N):
                    out[u, v, w] += x[t]*B[g[u], g[v], g[w]]


@njit(cache=True)
def _last_two(out, x, B, plus):
    """out[u; v, w] += sum_t sum_k x[k; t, t + u] B[k, t + v, t + w]."""
    N = len(plus)
    a, b = np.empty((N, N), np.complex128), np.empty((N, N*N), np.complex128)
    flat = out.reshape(N, N*N)
    for t in range(N):
        g = plus[t]
        for k in range(N):
            for u in range(N):
                a[u, k] = x[k, t, g[u]]
            for v in range(N):
                for w in range(N):
                    b[k, v*N + w] = B[k, g[v], g[w]]
        flat += a @ b


@njit(cache=True)
def _last_three(out, s, x, B, D):
    """out[M2 - M1, M3 - M1, l - M1] += x B[K1, K2, l] for all l."""
    N = len(D)
    for e in range(len(x)):
        m = s[2, e]
        u, v = D[s[3, e], m], D[s[4, e], m]
        for l in range(N):
            out[u, v, D[l, m]] += x[e]*B[s[0, e], s[1, e], l]


def last(bra, X, S, L):
    """sum_t B'(t, t + x_2, t + x_3, t + x_4) for the components of dd_exact.py, which is antisymmetric in equal nucleons."""
    N, D = L**3, differences(L)
    minus = D[0]
    plus = D[:, minus].copy()                           # t + u
    out = []
    for comp in COMPONENTS[S]:
        total = np.zeros((N,)*3, complex)
        for r in (1, 2, 3):
            for (a, b), (s, rest, sign, number) in _subsets(comp, r).items():
                y, used = np.zeros((N,)*3, complex), False
                if r == 1:
                    B = bra.get(b)
                    if B is not None and a[0] in X.one:
                        _last_one(y, X.one[a[0]], np.ascontiguousarray(B), D, plus)
                        used = True
                elif r == 2:
                    for q in range(4):
                        B = bra.get((q,) + b)
                        if B is not None and (q,) + a in X.two:
                            _last_two(y, X.two[(q,) + a], np.ascontiguousarray(B), plus)
                            used = True
                else:
                    for (K, M), parts in X.three.items():
                        B = bra.get(K + b)
                        if M != tuple(sorted(a)) or B is None:
                            continue
                        for c, t, x in parts:
                            # one of the orders of equal components, with the number of the orders
                            perms = [q for q in itertools.permutations(range(3)) if tuple(c[2 + i] for i in q) == a]
                            _last_three(y, t[[0, 1] + [2 + i for i in perms[0]]], _sign(perms[0])*len(perms)*x, np.ascontiguousarray(B), D)
                            used = True
                if used:
                    total += number*sign*relative(y, s + rest, D)
        out.append(total)
    return antisymmetric(np.array(out), S, L)


def relative(y, order, D):
    """The amplitudes y[u, v, w] of the nucleons in the positions order[1:] relative to the nucleon order[0], for the nucleons 1 to 3 relative to the nucleon 0."""
    N, where = len(D), np.argsort(order)
    if where[0] == 0:
        return y.transpose([where[i] - 1 for i in (1, 2, 3)])
    x = np.ogrid[:N, :N, :N]                            # positions of the nucleons 1, 2, 3 relative to the nucleon 0
    position = [None, *x]
    first = order[0]
    ref = position[first]
    return y[tuple(D[0][ref] if i == 0 else D[position[i], ref] for i in order[1:])]


def antisymmetric(y, S, L):
    """The part of y that is antisymmetric in equal nucleons."""
    D, out = differences(L), []
    for comp, x in zip(COMPONENTS[S], y):
        if comp[0] == comp[1]:
            x = (x - relative(x, (1, 0, 2, 3), D))/2
            x = (x - x.transpose(0, 2, 1))/2
        out.append(x)
    return np.array(out)


def product_bra(operators, bits, S, L, ranks):
    """The amplitudes of <0| X_1 X_2 X_3 X_4 in the normalization of dd_exact.py for sum_x O(x)/L^(3/2), without the phase from the energy 6 t of each nucleon."""
    N, X = L**3, [Operator(op, bits, L**3, r) for op, r in zip(operators, ranks)]
    bra = Bra({(c,): v for c, v in X[0].one.items()}, 1)
    parts = {tuple(sorted(s)) for comp in COMPONENTS[S] for k in (2, 3) for s in itertools.combinations(comp, k)}
    for k in (2, 3):
        bra = extend(bra, X[k - 1], [c for c in parts if len(c) == k])
    y = last(bra, X[3], S, L)
    return np.array([-x*(0.5 if c[0] == c[1] else 1.0) for c, x in zip(COMPONENTS[S], y)])
