"""Exact expansion of the evolved density probe Theta(t) in strings of c, c^dag, and n, its operator entanglement, and the correlators of truncated expansions, for small boxes.

The strings are products over the modes of the factors {1, c, c^dag, n - f}. With the state without correlations rho_f = prod_m [f n_m + (1 - f)(1 - n_m)] of the filling f, they are orthogonal for

    (A, B) = Tr(rho_f A^dag B).

For f = 1/2 this is the Hilbert-Schmidt product, and the strings are sums of Majorana monomials of one length. rho_f is a function of the number of nucleons and commutes with H. Therefore, the norm of Theta(t) is conserved for every f, and
the distribution over the strings depends on the density through f. The rank of a string is the number of pairs of c^dag and c, i.e. (N_c + N_c^dag)/2 + N_n.

H and Theta conserve the number of nucleons of each of the C components. The number of strings of one component on N sites with this property is D = binomial(2 N, N), and Theta(t) has D^C coefficients. The factors of different components are even and
commute, so that the coefficients are an array with one index for each component. Theta(t) is obtained from the eigenstates of H for all numbers of nucleons.

For a cut of the sites or of the components into two parts, Theta = sum_k s_k L_k R_k with operators L_k and R_k that are orthonormal in the same product. The number of terms is the bond dimension of a matrix product operator at this cut, and the operator
entanglement is the entropy of s_k^2/sum s^2. In each component, the product prod c^dag prod c is brought to the order in which the operators of the left part come first, and the sign of this change is included. The signs from the order of the
components are the same for all elements of a block with given changes of the numbers of nucleons at the left, and do not change s_k.
"""
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb

import numpy as np
from scipy.sparse import csr_matrix


def _count(bits, below):
    return bin(bits & ((1 << below) - 1)).count("1")


def _hop(state, create, remove):
    """The state and the sign of prod c^dag_create prod c_remove |state>, for an occupation state prod c^dag |0> in the order of the sites, given by its bits."""
    sign = 1
    for m in reversed(remove):
        sign *= (-1)**_count(state, m)
        state ^= 1 << m
    for m in reversed(create):
        sign *= (-1)**_count(state, m)
        state |= 1 << m
    return state, sign


class ComponentStrings:
    """The D strings of one component on N sites and the matrices between them and the elements <a|O|b>, with a and b of the same number of nucleons."""

    def __init__(self, N):
        self.N, self.D = N, comb(2*N, N)
        self.sets = [[sum(1 << m for m in s) for s in combinations(range(N), n)] for n in range(N + 1)]
        self.pair, number = {}, 0
        self.block = []                                 # number of the element (a, b) for each number of nucleons
        for sets in self.sets:
            k = len(sets)
            self.block.append(number + np.arange(k*k).reshape(k, k))
            for i, a in enumerate(sets):
                for j, b in enumerate(sets):
                    self.pair[a, b] = number + i*k + j
            number += k*k
        self.occupation = np.array([bin(b).count("1") for sets in self.sets for a in sets for b in sets])
        self.strings = []                               # (sites of c^dag, sites of c, sites of n - f)
        for k in range(N//2 + 1):
            for create in combinations(range(N), k):
                for remove in combinations([m for m in range(N) if m not in create], k):
                    rest = [m for m in range(N) if m not in create + remove]
                    self.strings += [(create, remove, tuple(m for i, m in enumerate(rest) if p >> i & 1)) for p in range(1 << len(rest))]
        self.rank = np.array([len(c) + len(n) for c, _, n in self.strings])

    def matrix(self, f):
        """The sparse matrix of the elements <a|S|b> of the normalized strings, as (string, element)."""
        rows, columns, values = [], [], []
        i = 0
        while i < len(self.strings):
            create, remove, _ = self.strings[i]
            rest = [m for m in range(self.N) if m not in create + remove]
            size = 1 << len(rest)
            single = np.array([[1.0, 1.0], [-f, 1 - f]])/np.sqrt([[1.0], [f*(1 - f)]])
            table = np.ones((1, 1))
            for _ in rest:
                table = np.kron(single, table)          # the first site of rest is the lowest bit
            table = table/np.sqrt(f*(1 - f))**len(create)
            for p in range(size):
                fixed = sum(1 << m for j, m in enumerate(rest) if p >> j & 1)
                b = fixed + sum(1 << m for m in remove)
                a, sign = _hop(b, create, remove)
                rows.append(i + np.arange(size))
                columns.append(np.full(size, self.pair[a, b]))
                values.append(sign*table[:, p])
            i += size
        return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(self.D, self.D))

    def weights(self, f):
        """The probability of b in rho_f for each element (a, b)."""
        return f**self.occupation*(1 - f)**(self.N - self.occupation)

    def cut(self, left):
        """For each change d of the number of nucleons at the sites left, the array (L, R) of the strings that are the product of the string L at the left and R at the right, and the array of the signs from the order of the operators."""
        def sign(x):
            """The sign for moving the elements of x in left to the front."""
            return (-1)**sum(a not in left and b in left for a, b in combinations(x, 2))
        left, found = set(left), {}
        for i, (create, remove, n) in enumerate(self.strings):
            part = lambda inside: tuple(tuple(m for m in x if (m in left) == inside) for x in (create, remove, n))
            a, b = part(True), part(False)
            found.setdefault(len(a[0]) - len(a[1]), []).append((a, b, i, sign(create)*sign(remove)*(-1)**(len(a[1])*len(b[0]))))
        out = {}
        for d, x in found.items():
            rows, columns = ({v: i for i, v in enumerate(sorted({y[k] for y in x}))} for k in (0, 1))
            out[d] = np.full((len(rows), len(columns)), -1), np.zeros((len(rows), len(columns)))
            for a, b, i, s in x:
                out[d][0][rows[a], columns[b]], out[d][1][rows[a], columns[b]] = i, s
        return out


class OperatorGrowth:
    """Theta(t) for the box (OpenBox in exact_box.py) with C components, where theta is the diagonal of the density probe and scale multiplies the interaction."""

    def __init__(self, box, C, theta, scale=1.0):
        self.C, self.N, self.box, self.theta = C, box.N, box, theta
        self.S = ComponentStrings(box.N)
        self.rank = sum(self.S.rank.astype(np.int16).reshape([-1 if i == j else 1 for i in range(C)]) for j in range(C))
        N, sets = box.N, self.S.sets
        self.bits = [np.array([[s >> m & 1 for m in range(N)] for s in x], float) for x in sets]
        self.T = []
        for x in sets:
            index, T = {s: i for i, s in enumerate(x)}, np.zeros((len(x),)*2)
            for j, b in enumerate(x):
                for m in range(N):
                    if b >> m & 1:
                        for k in range(N):
                            if box.h[k, m] != 0 and (k == m or not b >> k & 1):
                                a, sign = _hop(b, (k,), (m,))
                                T[index[a], j] += sign*box.h[k, m]
            self.T.append(T)
        self.V, self.sectors = scale*box.V, {}
        for n in combinations_with_replacement(range(N + 1), C):
            E, U, number = self.solve(n)
            self.sectors[n] = E, U, U.T @ ((number @ theta)[:, None]*U)

    def solve(self, n):
        """The energies and the eigenstates for the numbers n of nucleons of the components, and the occupations of the sites, as (state, site)."""
        shape = [len(self.S.sets[k]) for k in n]
        number = sum(self.bits[k].reshape([shape[i] if i == j else 1 for i in range(self.C)] + [self.N]) for j, k in enumerate(n))
        number = np.broadcast_to(number, shape + [self.N]).reshape(-1, self.N)
        H = np.diag(((number @ self.V)*number).sum(axis=1)/2 - number @ np.diag(self.V)/2)
        for j, k in enumerate(n):
            H += np.kron(np.kron(np.eye(int(np.prod(shape[:j]))), self.T[k]), np.eye(int(np.prod(shape[j + 1:]))))
        return *np.linalg.eigh(H), number

    def elements(self, t, dtype=complex):
        """<a|Theta(t)|b> as an array with one index for each component. With complex64 the coefficients are also computed in single precision, which is required for 8 sites and C = 2 (1.7e8 coefficients)."""
        C, S = self.C, self.S
        out = np.zeros((S.D,)*C, dtype)
        for n, (E, U, O) in self.sectors.items():
            phase = np.exp(1j*E*t)
            X = U @ (phase[:, None]*O*phase.conj()) @ U.T
            shape = [len(S.sets[k]) for k in n]
            X = X.reshape(shape*2).transpose([i + j*C for i in range(C) for j in range(2)]).reshape([k*k for k in shape])
            for p in set(permutations(range(C))) if len(set(n)) > 1 else [tuple(range(C))]:
                out[np.ix_(*(S.block[n[i]].ravel() for i in p))] = X.transpose(p)
        return out

    def transform(self, X, M):
        """The matrix M applied to every index of X."""
        if X.dtype == np.complex64:
            M = M.astype(np.float32)
        for _ in range(self.C):
            X = (M @ X.reshape(len(X), -1)).reshape(X.shape)
            X = np.ascontiguousarray(np.moveaxis(X, 0, -1))
        return X

    def coefficients(self, X, f):
        """The coefficients of the operator with the elements X in the normalized strings. The part proportional to 1 is not removed."""
        return self.transform(X, self.S.matrix(f).multiply(self.S.weights(f)).tocsr())

    def functional(self, A, f):
        """The array v with <Psi|O (Theta^dag - <Theta^dag>)|Psi> = sum_S c_S v_S for the ground state of A nucleons with A/C nucleons in each component, the energies and strengths of the exact response, and the ground state energy."""
        n, C, S = (A//self.C,)*self.C, self.C, self.S
        E, U, number = self.solve(n)
        psi = U[:, 0]
        chi = (number @ self.theta.conj())*psi
        chi = chi - (psi @ chi)*psi
        shape = [len(S.sets[k]) for k in n]
        X = np.zeros((S.D,)*C, complex)
        X[np.ix_(*(S.block[k].ravel() for k in n))] = np.outer(psi, chi).reshape(shape*2).transpose([i + j*C for i in range(C) for j in range(2)]).reshape([k*k for k in shape])
        return self.transform(X, S.matrix(f)), (E - E[0], np.abs(U.T @ chi)**2), E[0]

    def blocks(self, sites=None, components=None):
        """The blocks of a cut into the sites and the other ones, or into the first components and the other ones, as a function that gives the matrices (L, R) of an array of coefficients, and their multiplicities for arrays that are symmetric in the components."""
        C = self.C
        if components is not None:
            k = components
            return lambda X: iter([(1, X.reshape(self.S.D**k, -1))])
        cut = self.S.cut(sites)

        def run(X):
            for d in combinations_with_replacement(sorted(cut), C):
                index = [cut[x][0] for x in d]
                Y = X[np.ix_(*(i.ravel() for i in index))]
                for j, x in enumerate(d):
                    Y = Y*cut[x][1].reshape([-1 if i == j else 1 for i in range(C)])
                Y = Y.reshape([k for i in index for k in i.shape])
                rows = int(np.prod([i.shape[0] for i in index]))
                yield len(set(permutations(d))), Y.transpose([2*i for i in range(C)] + [2*i + 1 for i in range(C)]).reshape(rows, -1)
        return run


def traceless(c):
    """The coefficients without the string 1, which is the first one."""
    c = c.copy()
    c[(0,)*c.ndim] = 0
    return c


def needed(p, delta):
    """The smallest number of the weights p for which the omitted part of their sum is at most delta."""
    p = np.sort(np.asarray(p))[::-1]
    return int(np.searchsorted(np.cumsum(p), (1 - delta)*p.sum()) + 1)


def entropy(p):
    p = p[p > 0]/p.sum()
    return float(-np.sum(p*np.log(p)))


def schmidt(blocks, c, v=None):
    """The values s_k^2 of the operator with the coefficients c at a cut in decreasing order, and for the functional v also the contribution of each term to sum_S c_S v_S. Blocks with a multiplicity are repeated."""
    values, parts = [], []
    if v is None:
        for m, B in blocks(c):
            G = B @ B.conj().T if B.shape[0] <= B.shape[1] else B.conj().T @ B
            values += [np.maximum(np.linalg.eigvalsh(G), 0)]*m
        return np.sort(np.concatenate(values))[::-1]
    for (m, B), (_, F) in zip(blocks(c), blocks(v)):
        u, s, w = np.linalg.svd(B, full_matrices=False)
        values += [s**2]*m
        parts += [s*np.einsum("rk,rk->k", u, F @ w.T)]*m
    values, parts = np.concatenate(values), np.concatenate(parts)
    order = np.argsort(-values, kind="stable")
    return values[order], parts[order]
