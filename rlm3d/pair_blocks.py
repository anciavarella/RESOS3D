"""Correlators of two deuterons from separately evolved products c c, truncated by the size of the coefficients.

The interpolating operator is O = sum F_L(n, n') (-1)^M B_{n L M} B_{n' L -M}, where the block B_{n L M} annihilates a proton and a neutron with spin up at the radius r_n with
the angular momentum L M. Every block is evolved separately, and it is a sum of normal ordered terms

    B(t) = R_2 c c + R_3p p^dag c c c + R_3n n^dag c c c + R_4 p^dag n^dag c c c c + ... ,

where p^dag and n^dag create a proton and a neutron. The terms that are written are all terms that contribute to the product of two blocks between the vacuum and two protons and two neutrons.
The blocks are evolved exactly with the eigenstates of the Hamiltonian of up to four nucleons, and the coefficients below a cutoff are removed
before the multiplication. No error of a propagation with a cutoff is included, so that the number of coefficients is a lower estimate for such a propagation.

The Hamiltonian and the sources are real. Therefore, <0| O(t) O^dag |0> is the product of <0| O(t/2) with its own transpose, and the blocks c^dag c^dag are not evolved again.
"""
from itertools import combinations, permutations

import numpy as np
import scipy.sparse as sp

from .angular import gpair, orbitals
from .basis import HBARC
from .factorized import FourNucleons, subset_weights


class PairBlocks:
    """The blocks and the eigenstates for omega = 0. c is the coupling with the index (L, radius).

    States with two protons are stored for p1 < p2, and those with two neutrons for n1 < n2, with the order p1 p2 n1 n2 of the creation operators.
    """

    def __init__(self, p, c, k=0.2, b=4.0):
        if p.omega:
            raise ValueError("the blocks require omega = 0")
        self.p, o = p, orbitals(p.l_max)
        d, r = len(o), p.a*np.arange(1, p.n_r + 1)
        self.D = D = p.n_r*d
        l, m = np.array(o).T
        self.m, self.parity = np.tile(m, p.n_r), np.tile(l % 2, p.n_r)
        kin = HBARC**2/(2*p.m_n)
        hop = (2*np.eye(p.n_r) - np.eye(p.n_r, k=1) - np.eye(p.n_r, k=-1))*kin/p.a**2
        self.h = np.kron(hop, np.eye(d)) + np.diag((kin*l*(l + 1)/r[:, None]**2).ravel())
        self.labels = [(n, L, M) for n in range(p.n_r) for L in range(2*p.l_max + 1) for M in range(-L, L + 1)]
        g = {(L, M): np.array([[gpair(*u, *v, L, M) for v in o] for u in o]) for _, L, M in self.labels}
        self.blocks = np.zeros((len(self.labels), D, D))
        for q, (n, L, M) in enumerate(self.labels):
            self.blocks[q, n*d:(n + 1)*d, n*d:(n + 1)*d] = g[L, M]
        strength = np.array([c[min(L, p.l_max), n]/(p.a*r[n]**2) for n, L, _ in self.labels])
        B = self.blocks.reshape(len(strength), -1)
        self.v = sp.csr_matrix(B.T @ (strength[:, None]*B))            # contact interaction of a proton and a neutron
        x, w = np.polynomial.legendre.leggauss(40)
        plus, minus = (r[:, None, None]**2 + r[None, :, None]**2 + s*2*r[:, None, None]*r[None, :, None]*x for s in (1, -1))
        wave = np.exp(-plus/(8*b**2))*np.sinc(k*np.sqrt(np.maximum(minus, 0))/np.pi)
        self.F = np.zeros((len(strength),)*2)
        for i, (n, L, M) in enumerate(self.labels):
            f = 2*np.pi*wave[n] @ (w*np.polynomial.legendre.Legendre.basis(L)(x))*(-1)**M*c[min(L, p.l_max), n]*c[min(L, p.l_max)]
            for n2 in range(p.n_r):
                self.F[i, self.labels.index((n2, L, -M))] = f[n2]
        self.F /= np.sqrt(np.sum((B.T @ self.F @ B)**2))
        self.weight = np.linalg.norm(self.F, axis=1)*np.linalg.norm(B, axis=1)
        self.i, self.j = np.triu_indices(D, 1)
        self.spaces = {x: self._diagonalize(*x) for x in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2))}

    def _pack(self, number):
        """The matrix from the products of one species to the states with increasing modes, and their quantum numbers."""
        D, P = self.D, len(self.i)
        if number == 0:
            return sp.identity(1), np.zeros(1, int), np.zeros(1, int)
        if number == 1:
            return sp.identity(D), self.m, self.parity
        rows = np.arange(P)
        Q = sp.csr_matrix((np.repeat([1, -1], P)/np.sqrt(2), (np.r_[rows, rows], np.r_[self.i*D + self.j, self.j*D + self.i])), (P, D*D))
        return Q, self.m[self.i] + self.m[self.j], self.parity[self.i] ^ self.parity[self.j]

    def _diagonalize(self, n_p, n_n):
        """List of (states, eigenvalues, eigenvectors) for each value of M and the parity."""
        D, one = self.D, sp.identity
        (Qp, mp, pp), (Qn, mn, pn) = self._pack(n_p), self._pack(n_n)
        h, Q = sp.csr_matrix(self.h), sp.kron(Qp, Qn, format='csr')
        rest_p, rest_n = D**max(n_p - 1, 0), D**max(n_n - 1, 0)
        H = 0
        if n_p:
            H = H + n_p*sp.kron(sp.kron(h, one(rest_p)), one(D**n_n))
        if n_n:
            H = H + n_n*sp.kron(one(D**n_p), sp.kron(h, one(rest_n)))
        if n_p and n_n:             # the first proton and the first neutron, with the other nucleons between and after them
            v = self.v.tocoo()
            (a, b), (e, f) = np.divmod(v.row, D), np.divmod(v.col, D)
            y, z = (x.ravel() for x in np.meshgrid(np.arange(rest_p), np.arange(rest_n), indexing='ij'))

            def index(first, second):
                return (((first[:, None]*rest_p + y)*D + second[:, None])*rest_n + z).ravel()
            H = H + n_p*n_n*sp.csr_matrix((np.repeat(v.data, len(y)), (index(a, b), index(e, f))), (D**(n_p + n_n),)*2)
        H = (Q @ H.tocsr() @ Q.T).tocsr()
        M, parity = np.add.outer(mp, mn).ravel(), np.bitwise_xor.outer(pp, pn).ravel()
        out = {}
        for key in sorted(set(zip(M.tolist(), parity.tolist()))):
            s = np.flatnonzero((M == key[0]) & (parity == key[1]))
            out[key] = (s, *np.linalg.eigh(H[s][:, s].toarray()))
        return out

    def _rank_2(self, R, space):
        """Matrix elements of R[p, n] c_n c_p for the additional nucleons in space, with the index (final, initial)."""
        i, j, D, P = self.i, self.j, self.D, len(self.i)
        if space == (2, 1):
            out, q, n = np.zeros((D, P, D), complex), np.arange(P)[:, None], np.arange(D)
            out[j[:, None], q, n] -= R[i]
            out[i[:, None], q, n] += R[j]
            return out
        if space == (1, 2):
            out, q, n = np.zeros((D, D, P), complex), np.arange(P), np.arange(D)[:, None]
            out[j, n, q] += R[:, i]
            out[i, n, q] -= R[:, j]
            return out
        out, q, n = np.zeros((D, D, P, P), complex), np.arange(P)[:, None], np.arange(P)
        for s, a, b in ((1, i, j), (-1, j, i)):
            for u, e, f in ((1, i, j), (-1, j, i)):
                out[b[:, None], f, q, n] -= s*u*R[a][:, e]
        return out

    def _rank_3(self, Rp, Rn):
        """Matrix elements of the terms of rank 3 between one proton and one neutron and four nucleons."""
        i, j, D, P = self.i, self.j, self.D, len(self.i)
        out, q = np.zeros((D, D, P, P), complex), np.arange(P)
        for s, a, b in ((1, i, j), (-1, j, i)):
            for x in range(D):
                out[x, b, :, q] += s*Rp[x][:, a].T
                out[b, x, q, :] -= s*Rn[x][a]
        return out

    def prepare(self, q):
        """The block q between the eigenstates of the sectors."""
        _, L, M = self.labels[q]
        b, D, P, out = self.blocks[q].astype(complex), self.D, len(self.i), {}
        for space in ((1, 1), (2, 1), (1, 2), (2, 2)):
            low = (space[0] - 1, space[1] - 1)
            full = b.reshape(1, -1) if space == (1, 1) else self._rank_2(b, space)
            full = full.reshape(D**sum(low), -1).real
            lower = {(0, 0): (np.zeros(1, int), np.zeros(1), np.eye(1))} if low == (0, 0) else self.spaces[low]
            parts = []
            for (M2, parity), (s, e, u) in lower.items():
                key = (M2 + M, parity ^ (L % 2))
                if key in self.spaces[space]:
                    s4, e4, u4 = self.spaces[space][key]
                    parts.append((s, e, u, s4, e4, u4, u.T @ full[np.ix_(s, s4)] @ u4))
            out[space] = (full.shape, parts)
        return out

    def coefficients(self, prepared, t):
        """R_2[p, n], R_3p[p', (p1 p2), n], R_3n[n', p, (n1 n2)], and R_4[p', n', (p1 p2), (n1 n2)] of the block at the time t."""
        D, P, x = self.D, len(self.i), {}
        for space, (shape, parts) in prepared.items():
            y = np.zeros(shape, complex)
            for s, e, u, s4, e4, u4, w in parts:
                w = np.exp(1j*e*t)[:, None]*w*np.exp(-1j*e4*t)
                y[np.ix_(s, s4)] = u @ ((w.real @ u4.T) + 1j*(w.imag @ u4.T))
            x[space] = y
        R2 = x[1, 1].reshape(D, D)
        Rp = x[2, 1].reshape(D, P, D) - self._rank_2(R2, (2, 1))
        Rn = x[1, 2].reshape(D, D, P) - self._rank_2(R2, (1, 2))
        return R2, Rp, Rn, x[2, 2].reshape(D, D, P, P) - self._rank_2(R2, (2, 2)) - self._rank_3(Rp, Rn)

    def multiply(self, v, R):
        """<0| (sum v[p, n] c_n c_p) B |p1 p2 n1 n2> for the terms R of the block B."""
        R2, Rp, Rn, R4 = R
        i, j, P = self.i, self.j, len(self.i)
        out = v.ravel() @ R4.reshape(self.D**2, -1)
        out = out.reshape(P, P).copy()
        x, y = np.tensordot(v, Rp, (0, 0)), np.tensordot(v, Rn, (1, 0))       # [n', (p1 p2), n] and [p', p, (n1 n2)]
        q = np.arange(P)
        for s, a, b in ((1, i, j), (-1, j, i)):
            out += s*x[b, :, a].T
            out -= s*y[b, a, :]
            for u, e, f in ((1, i, j), (-1, j, i)):
                out -= s*u*R2[a][:, e]*v[b][:, f]
        return out

    def source(self):
        """The state of the interpolating operator with the four nucleons."""
        out = 0
        for q in range(len(self.labels)):
            v = np.tensordot(self.F[:, q], self.blocks, 1)
            D, P = self.D, len(self.i)
            out = out + self.multiply(v, (self.blocks[q], np.zeros((D, P, D)), np.zeros((D, D, P)), np.zeros((D, D, P, P))))
        return out

    def evolve(self, state, t):
        """<0| O(t) from the eigenstates of four nucleons."""
        x, out = state.ravel(), np.zeros(state.size, complex)
        for s, e, u in self.spaces[2, 2].values():
            out[s] = u @ (np.exp(-1j*e*t)*(u.T @ x[s]))
        return out.reshape(state.shape)

    def pairs(self, t):
        """R_2 of all blocks at the time t, with the index (block, p, n)."""
        x = self.blocks.reshape(len(self.blocks), -1)
        out = np.zeros(x.shape, complex)
        for s, e, u in self.spaces[1, 1].values():
            out[:, s] = (x[:, s] @ u*np.exp(-1j*e*t)) @ u.T
        return out.reshape(self.blocks.shape)

    def disconnected(self, t):
        """The correlator of two deuterons that do not interact."""
        n = len(self.blocks)
        W = self.pairs(t).reshape(n, -1) @ self.blocks.reshape(n, -1).T       # evolved block with block
        return 2*np.sum(self.F*(W @ self.F @ W.T))


def truncated_product(B, prepared, t, deltas, ranks=(2, 3, 4)):
    """<0| O(t) from the truncated blocks, and the numbers of coefficients, both with the index delta.

    A coefficient is removed if its magnitude times the weight of the block in O is below delta. The numbers have the index (delta, block, rank - 2).
    The last result is the sum of the squared coefficients with the index (block, rank - 2).
    """
    R2 = B.pairs(t)
    size = B.weight[:, None, None]
    states, counts, norms = [0]*len(deltas), np.zeros((len(deltas), len(B.labels), 3), np.int64), []
    first = [np.where(np.abs(R2)*size < max(x, 1e-13), 0, R2) for x in deltas]
    v = [np.tensordot(B.F.T, x, 1) for x in first]
    for q in range(len(B.labels)):
        R = B.coefficients(prepared[q] if isinstance(prepared, list) else prepared(q), t)
        magnitude = [np.abs(x)*B.weight[q] for x in R]
        norms.append([np.sum(np.abs(R[0])**2), sum(np.sum(np.abs(x)**2) for x in R[1:3]), np.sum(np.abs(R[3])**2)])
        for k, delta in enumerate(deltas):
            keep = [m >= max(delta, 1e-13) for m in magnitude]
            for n, x in enumerate(keep):
                rank = (2, 3, 3, 4)[n]
                if rank not in ranks:
                    x[...] = False
                counts[k, q, rank - 2] += np.count_nonzero(x)
            states[k] = states[k] + B.multiply(v[k][q], [x*y for x, y in zip(R, keep)])
    return states, counts, np.array(norms)


class NucleonPairs(FourNucleons):
    """The operator B^N with N pairs of a proton and a neutron with spin up, for a test of the blocks of N = 2 in systems with more nucleons.

    B = sum_n C(r_n) exp(-r_n^2/(2 w^2)) B_{n 0 0} with the blocks of the module docstring. The nucleons are p1, n1, p2, n2, ... , and the amplitudes are stored
    as in FourNucleons. c is the coupling C(r_n).
    """

    def __init__(self, p, c, pairs):
        super().__init__(p, c)
        self.pairs = pairs

    @staticmethod
    def interacting(pair):
        return (pair[0] - pair[1]) % 2 == 1

    def spectrum(self, nucleons):
        key = tuple(i % 2 for i in nucleons)
        if key not in self.spectra:
            size = self.dim**len(nucleons)
            one = np.eye(size).reshape(*(self.dim if i in nucleons else 1 for i in range(2*self.pairs)), size)
            self.spectra[key] = np.linalg.eigh(self.apply(one, nucleons).reshape(size, size))
        return self.spectra[key]

    def source(self, w=4.0):
        """The amplitude of B^N before the antisymmetrization. The norm is one."""
        r = self.p.a*np.arange(1, self.p.n_r + 1)
        o = orbitals(self.p.l_max)
        g = np.array([[gpair(*u, *v, 0, 0) for v in o] for u in o])
        one = np.kron(np.diag(self.v[:, -1]*r**2*np.exp(-r**2/(2*w**2))), g)
        out = one = one/np.linalg.norm(one)
        for _ in range(self.pairs - 1):
            out = np.multiply.outer(out, one)
        return out

    def antisymmetrize(self, x):
        """Projection onto the states that are antisymmetric in the protons and in the neutrons."""
        for species in (0, 1):
            axes, total = [2*k + species for k in range(self.pairs)], 0
            for q in permutations(range(self.pairs)):
                order = list(range(2*self.pairs))
                for k, n in zip(axes, q):
                    order[k] = axes[n]
                total = total + round(np.linalg.det(np.eye(self.pairs)[list(q)]))*x.transpose(order)
            x = total/np.prod(range(1, self.pairs + 1))
        return x

    def product(self, source, t, rank):
        """<0| O(t) from separately evolved operators B(t) with at most rank annihilation operators."""
        x = source.astype(complex)
        for k in range(self.pairs):
            before, total = tuple(range(2*k)), 0
            for size, weight in enumerate(subset_weights(2*k, min(rank - 2, 2*k))):
                for S in combinations(before, size) if weight else ():
                    total = total + weight*self.evolve(self.evolve(x, S, -t), S + (2*k, 2*k + 1), t)
            x = total
        return x
