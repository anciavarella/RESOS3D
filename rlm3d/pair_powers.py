"""The product B(t)^N of separately evolved pairs with a cutoff of the rank, for up to four pairs.

B is the operator of NucleonPairs in pair_blocks.py, which annihilates a proton and a neutron with spin up at one point. The states are stored for increasing modes of the protons and of the
neutrons, with the creation operators of the protons before those of the neutrons. A term of B(t) contains a operators p^dag, a + 1 operators p, b operators n^dag, and b + 1 operators n, and its
rank is a + b + 2. Its coefficients R_ab are obtained from the matrix elements of B(t) between a protons and b neutrons and a + 1 protons and b + 1 neutrons, from which the terms of
lower rank are subtracted. They do not depend on N. All states are evolved with the Chebyshev expansion.
"""
from itertools import combinations
from math import comb

import numpy as np
import scipy.sparse as sp
from scipy.special import jv

from .angular import gpair, orbitals
from .basis import HBARC


class PairPowers:
    """The operator B, its coefficients R_ab, and the exact states of up to max_pairs pairs. c is the coupling C(r_n) in MeV fm^3."""

    def __init__(self, p, c, max_pairs, w=4.0):
        if p.omega:
            raise ValueError("omega = 0 is required")
        o, r = orbitals(p.l_max), p.a*np.arange(1, p.n_r + 1)
        d, self.D = len(o), p.n_r*len(o)
        l = np.array(o)[:, 0]
        kin = HBARC**2/(2*p.m_n)
        hop = (2*np.eye(p.n_r) - np.eye(p.n_r, k=1) - np.eye(p.n_r, k=-1))*kin/p.a**2
        self.h = sp.csr_matrix(np.kron(hop, np.eye(d)) + np.diag((kin*l*(l + 1)/r[:, None]**2).ravel()))
        c, V = np.broadcast_to(c, p.n_r), 0
        for L in range(2*p.l_max + 1):
            for M in range(-L, L + 1):
                g = np.array([[gpair(*u, *v, L, M) for v in o] for u in o])
                for n in range(p.n_r):
                    e = np.zeros(p.n_r)
                    e[n] = 1
                    x = sp.csr_matrix(np.kron(np.diag(e), g).reshape(-1, 1))
                    V = V + c[n]/(p.a*r[n]**2)*(x @ x.T)
        self.v = V.tocoo()
        self.v.sum_duplicates()
        g = np.array([[gpair(*u, *v, 0, 0) for v in o] for u in o])
        B = np.kron(np.diag(c*np.exp(-r**2/(2*w**2))), g)
        self.B = B/np.linalg.norm(B)
        self.max_pairs = max_pairs
        self.subsets = [list(combinations(range(self.D), k)) for k in range(max_pairs + 1)]
        self.index = [{s: i for i, s in enumerate(x)} for x in self.subsets]
        self.splits, self.hamiltonians = {}, {}

    def split(self, j, k):
        """Sparse matrix from the states of k identical nucleons to the pairs (j nucleons, the other k - j nucleons), with the signs."""
        if (j, k) not in self.splits:
            rows, cols, signs, n = [], [], [], comb(self.D, k - j)
            for q in combinations(range(k), j):
                rest = [i for i in range(k) if i not in q]
                sign = (-1)**(sum(q) - j*(j - 1)//2)
                for i, s in enumerate(self.subsets[k]):
                    rows.append(self.index[j][tuple(s[a] for a in q)]*n + self.index[k - j][tuple(s[a] for a in rest)])
                    cols.append(i)
                    signs.append(sign)
            self.splits[j, k] = sp.csr_matrix((np.array(signs, float), (rows, cols)), (comb(self.D, j)*n, comb(self.D, k)))
        return self.splits[j, k]

    def hamiltonian(self, n_p, n_n):
        """Sparse Hamiltonian and an interval that contains its eigenvalues."""
        if (n_p, n_n) not in self.hamiltonians:
            D, sizes, H = self.D, [comb(self.D, n) for n in (n_p, n_n)], 0
            one = [sp.identity(n) for n in sizes]
            for q, n in enumerate((n_p, n_n)):
                if n:
                    W = self.split(1, n)
                    T = W.T @ sp.kron(self.h, sp.identity(comb(D, n - 1))) @ W
                    H = H + (sp.kron(T, one[1]) if q == 0 else sp.kron(one[0], T))
            if n_p and n_n:
                rest = [comb(D, n - 1) for n in (n_p, n_n)]
                y, z = (x.ravel() for x in np.meshgrid(*(np.arange(n) for n in rest), indexing='ij'))

                def rows(pair):
                    p, n = np.divmod(pair, D)
                    return (((p[:, None]*rest[0] + y)*D + n[:, None])*rest[1] + z).ravel()
                size = D*rest[0]*D*rest[1]
                big = sp.csr_matrix((np.repeat(self.v.data, len(y)), (rows(self.v.row), rows(self.v.col))), (size, size))
                W = sp.kron(self.split(1, n_p), self.split(1, n_n), format='csr')
                H = H + W.T @ big @ W
            H = sp.csr_matrix(H) if n_p + n_n else sp.csr_matrix((1, 1))
            H.sum_duplicates()
            diagonal = H.diagonal()
            radius = np.asarray(abs(H).sum(axis=1)).ravel() - np.abs(diagonal)
            self.hamiltonians[n_p, n_n] = H, (diagonal - radius).min(), (diagonal + radius).max()
        return self.hamiltonians[n_p, n_n]

    def evolve(self, x, nucleons, t, tol=1e-14):
        """exp(-i H t) on the last axis of x, whose states contain nucleons = (protons, neutrons)."""
        H, low, high = self.hamiltonian(*nucleons)
        if t == 0 or high == low:
            return x.astype(complex)*np.exp(-1j*low*t)
        y = np.ascontiguousarray(x.reshape(-1, H.shape[0]).T, complex)
        mid, half = (high + low)/2, 1.0001*(high - low)/2
        z = half*abs(t)
        n = int(z + 12*z**(1/3) + 30)
        b = 2*(-1j*np.sign(t))**np.arange(n)*jv(np.arange(n), z)
        b[0] /= 2
        old, new = y, (H @ y - mid*y)/half
        out = b[0]*old + b[1]*new
        for k in range(2, np.flatnonzero(np.abs(b) > tol)[-1] + 1):
            old, new = new, 2*(H @ new - mid*new)/half - old
            out += b[k]*new
        return (np.exp(-1j*mid*t)*out).T.reshape(x.shape)

    def lift(self, x, R, a, b, n_p, n_n):
        """x M for the term with the coefficients R_ab, from n_p - 1 protons and n_n - 1 neutrons to n_p protons and n_n neutrons.

        x has the index (row, protons, neutrons), and R has the index (state of a protons and b neutrons, state of a + 1 protons and b + 1 neutrons).
        """
        D, m = self.D, len(x)
        rest = [comb(D, n_p - 1 - a), comb(D, n_n - 1 - b)]
        low, high = [comb(D, a), comb(D, b)], [comb(D, a + 1), comb(D, b + 1)]

        def apply(W, y, axis):
            z = np.moveaxis(y, axis, 0)
            return np.moveaxis((W @ z.reshape(z.shape[0], -1)).reshape(W.shape[0], *z.shape[1:]), 0, axis)
        y = apply(self.split(a, n_p - 1), x, 1)
        y = apply(self.split(b, n_n - 1), y, 2).reshape(m, low[0], rest[0], low[1], rest[1])
        y = y.transpose(0, 2, 4, 1, 3).reshape(-1, low[0]*low[1]) @ R
        y = y.reshape(m, *rest, *high).transpose(0, 3, 1, 4, 2).reshape(m, high[0]*rest[0], high[1]*rest[1])
        return (-1)**n_p*apply(self.split(b + 1, n_n).T, apply(self.split(a + 1, n_p).T, y, 1), 2)

    def multiply(self, x, terms, n_p, n_n):
        """x B(t) for the terms {(a, b): R_ab}."""
        return sum(self.lift(x, R, a, b, n_p, n_n) for (a, b), R in terms.items() if a < n_p and b < n_n)

    def matrix_elements(self, a, b):
        """The matrix of B at t = 0 between a protons and b neutrons and a + 1 protons and b + 1 neutrons."""
        low = [comb(self.D, a), comb(self.D, b)]
        one = np.eye(low[0]*low[1]).reshape(-1, *low)
        return self.lift(one, self.B.reshape(1, -1), 0, 0, a + 1, b + 1).reshape(len(one), -1)

    def coefficients(self, dt, n_steps, max_rank):
        """Generator of {(a, b): R_ab} for the ranks up to max_rank at the times 0, dt, ..., n_steps dt."""
        orders = sorted(((a, b) for a in range(self.max_pairs) for b in range(self.max_pairs) if a + b + 2 <= max_rank), key=sum)
        Y = {q: self.matrix_elements(*q).astype(complex) for q in orders}
        for k in range(n_steps + 1):
            terms = {}
            for a, b in orders:
                low = [comb(self.D, a), comb(self.D, b)]
                M = self.evolve(Y[a, b].T, (a, b), -k*dt).T                  # exp(i H t) on the state with fewer nucleons
                one = np.eye(low[0]*low[1]).reshape(-1, *low)
                if terms:
                    M = M - self.multiply(one, {q: R for q, R in terms.items() if q[0] <= a and q[1] <= b}, a + 1, b + 1).reshape(M.shape)
                new = (-1)**(a + 1)*M
                terms[a, b] = new
            yield terms
            if k < n_steps:
                Y = {q: self.evolve(y, (q[0] + 1, q[1] + 1), dt) for q, y in Y.items()}

    def power(self, terms, pairs):
        """<0| B(t)^pairs for the given terms."""
        x = np.ones((1, 1, 1), complex)
        for k in range(1, pairs + 1):
            x = self.multiply(x, terms, k, k)
        return x[0]

    def source(self, pairs):
        """<0| B^pairs at t = 0."""
        return self.power({(0, 0): self.B.reshape(1, -1)}, pairs).real
