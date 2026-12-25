"""Correlators of two deuterons with S = 2 from separately evolved operators c(t) with weight 3 or 5, in a basis with a fixed total angular momentum.

The nucleons 1 and 2 are protons and 3 and 4 are neutrons, all with spin up, as in exact4b.py. The operator O = sum F c(1) c(3) c(2) c(4) contains the pairs (13) and (24). The operators act on <0| from left to right,
and the operator number n acts on n - 1 nucleons. With weight 5 the operators of the nucleons 1, 3, and 2 are exact, and the first truncation is that of the nucleon 4, which acts on three nucleons. Its terms of rank 4 (weight 7) are deleted.

Without a truncation c(t) of the nucleon 4 is U_123 = exp(i H_123 t) exp(-i H_1234 t) on the nucleons 1, 2, and 3, where H_S contains the one-body terms and the interactions of the nucleons in S. The part of rank up to k + 1 contains the
interaction with up to k of the other nucleons, and from the expansion in U_S = exp(i H_S t) exp(-i H_S4 t) it is

    weight 5    sum_(i<j) U_ij - sum_i U_i + U_0,
    weight 3    sum_i U_i - 2 U_0 .

If the operators of the second pair are evolved as one product c(2) c(4) (t), which acts on the nucleons 1 and 3, the terms up to rank 3 (weight 4) contain the interaction of the second pair with one nucleon of the first pair at a time, and

    weight 4    sum_i V_i - V_0,    V_S = exp(i H_S t) exp(-i H_S24 t) .

Therefore, the correlator with the truncation is obtained from evolutions of two and three nucleons that act on states of four nucleons, without the tensors of c(t). The evolution of two nucleons is computed from all levels, and that of three nucleons from an
expansion in Chebyshev polynomials with an error below 1e-10. This module gives the error of the truncation at sizes at which the operators cannot be evolved. It requires states of four nucleons and is not a propagation method.
"""
import numpy as np
from numba import njit, prange
import scipy.linalg as la
from scipy.special import jv
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from .angular import w3j
from .basis import HBARC
from .exact4b import _dipole, sixj


@njit(parallel=True, cache=True)
def _recursion(indptr, indices, data, center, radius, x, last, factor):
    """last = factor (H - center)/radius x - last for the columns of x."""
    for i in prange(x.shape[0]):
        for k in range(x.shape[1]):
            last[i, k] = -last[i, k] - factor*center/radius*x[i, k]
        for j in range(indptr[i], indptr[i + 1]):
            v, r = factor*data[j]/radius, indices[j]
            for k in range(x.shape[1]):
                last[i, k] += v*x[r, k]


@njit(parallel=True, cache=True)
def _accumulate(out, x, coefficients):
    """out[t] += coefficients[t] x, where the second half of the columns of x is the imaginary part."""
    q = out.shape[2]
    for i in prange(x.shape[0]):
        for t in range(out.shape[0]):
            c = coefficients[t]
            if c != 0:
                for k in range(q):
                    out[t, i, k] += c*(x[i, k] + 1j*x[i, k + q])


def chebyshev(H, bounds, x, times, tol=1e-12):
    """exp(-i H t) x for a real symmetric sparse matrix H, the columns of the complex array x, and the times, as an array (time, row, column)."""
    center, radius, q = sum(bounds)/2, (bounds[1] - bounds[0])/2, x.shape[1]
    z = radius*np.abs(times).max()
    n = np.arange(int(z + 12*z**(1/3) + 30))
    c = np.where(n == 0, 1, 2)*(-1j)**(n % 4)*np.exp(-1j*center*np.asarray(times))[:, None]*jv(n, radius*np.asarray(times)[:, None])
    c[np.abs(c) < 1e-16] = 0
    if np.abs(c[:, -1]).max() > tol:
        raise RuntimeError("the expansion is not converged")
    real = np.ascontiguousarray(np.concatenate([x.real, x.imag], axis=1))       # both parts are evolved with the same recursion
    out = np.zeros((len(times), len(x), q), complex)
    last, now = np.zeros_like(real), real
    _accumulate(out, now, c[:, 0])
    for k in n[1:]:
        _recursion(H.indptr, H.indices, H.data, center, radius, now, last, 1.0 if k == 1 else 2.0)
        last, now = now, last
        _accumulate(out, now, c[:, k])
    return out


class SeparateDeuterons:
    """The evolutions for the Hamiltonian of a TwoDeuterons T, and for sources F with the index (source, state) that are symmetric under the exchange of both pairs."""

    def __init__(self, T, sources):
        self.T, self.t, p = T, T.T, T.p
        self.p, self.N, self.nt = p, p.n_r, len(T.T)
        N, l_max, t = self.N, p.l_max, self.t
        index = np.full((l_max + 1,)*4 + (2*l_max + 1,), -1)
        index[tuple(t.T)] = np.arange(self.nt)
        self.index = index
        self.isospin = index[t[:, 2], t[:, 3], t[:, 0], t[:, 1], t[:, 4]]
        # [t', t] with t' = (l1, l3, l2, l4, K), i.e. the pairs (13) and (24) in place of (12) and (34)
        rows, cols, vals = [], [], []
        for i, (a, b, c, d, L) in enumerate(t.tolist()):
            for K in range(max(abs(a - c), abs(b - d)), min(a + c, b + d) + 1):
                rows.append(index[a, c, b, d, K])
                cols.append(i)
                vals.append((-1)**(b + L + c + K)*np.sqrt((2*L + 1)*(2*K + 1))*sixj(a, b, L, d, c, K))
        self.recoupling = sp.csr_matrix((vals, (rows, cols)), shape=(self.nt,)*2)
        r, kin = T.r, HBARC**2/(2*p.m_n)
        self.trap = p.m_n*p.omega**2/(4*HBARC**2)              # coefficient of r_i . r_j for each pair
        hop = T.hop*(np.eye(N, k=1) + np.eye(N, k=-1))
        self.radial = [hop + np.diag(2*kin/p.a**2 + self.trap/2*r**2 + kin*x*(x + 1)/r**2) for x in range(l_max + 1)]
        self.levels = [np.linalg.eigh(x) for x in self.radial]
        red = np.array([[(-1)**a*np.sqrt((2*a + 1)*(2*b + 1))*w3j(a, 1, b, 0, 0, 0) for b in range(l_max + 1)] for a in range(l_max + 1)])
        self.dipole = [sp.csr_matrix((v, (i, j)), shape=(self.nt,)*2) for i, j, v in (_dipole(t, index, red, q) for q in (0, 2))]     # (12) and (13)
        self.dipole = [x.tocsr() for x in self.dipole]
        self._pairs, self._triples = {}, {}
        self.F = np.asarray(sources, float).reshape((-1,) + T.shape)
        self.A = np.array([T.project(x) for x in self.F])

    # permutations, for states with the index (source, t, n1, n2, n3, n4) -------------------------------------------------

    def swap_protons(self, X):
        i, s = self.T.swap[:2]
        return X[:, i].transpose(0, 1, 3, 2, 4, 5)*s[None, :, None, None, None, None]

    def swap_neutrons(self, X):
        i, s = self.T.swap[2:]
        return X[:, i].transpose(0, 1, 2, 3, 5, 4)*s[None, :, None, None, None, None]

    def swap_isospin(self, X):
        """The nucleons (1, 2) are exchanged with (3, 4)."""
        return X[:, self.isospin].transpose(0, 1, 4, 5, 2, 3)

    def recouple(self, X, back=False):
        """The states in which the pairs (13) and (24) take the place of (12) and (34). The nucleons 2 and 3 are exchanged in the labels."""
        X = X.transpose(0, 1, 2, 4, 3, 5) if not back else X
        R, s = self.recoupling.T.tocsr() if back else self.recoupling, X.shape
        Y = (R @ np.ascontiguousarray(X.transpose(1, 0, 2, 3, 4, 5)).reshape(self.nt, -1)).reshape((self.nt, s[0]) + s[2:]).transpose(1, 0, 2, 3, 4, 5)
        return Y.transpose(0, 1, 2, 4, 3, 5) if back else Y

    # evolutions exp(-i H_S t) ------------------------------------------------------------------------------------

    def one_body(self, X, t, which):
        """exp(-i h t) X for the nucleon which = 0, ..., 3."""
        U = np.array([(u*np.exp(-1j*e*t)) @ u.T for e, u in self.levels])[self.t[:, which]]
        X = np.moveaxis(X, 2 + which, 2)
        s = X.shape
        return np.moveaxis((U[None] @ np.ascontiguousarray(X).reshape(s[:2] + (self.N, -1))).reshape(s), 2, 2 + which)

    def pair_levels(self, L, odd, contact):
        """The states (l, l') and the levels of two nucleons with the angular momentum L. The contact interaction is that of a proton and a neutron."""
        key = L, odd, contact
        if key not in self._pairs:
            N, l_max, r = self.N, self.p.l_max, self.T.r
            m = [(a, b) for a in range(l_max + 1) for b in range(l_max + 1) if abs(a - b) <= L <= a + b and (a + b) % 2 == odd]
            i = np.array([self.index[a, b, *self._partner(L, odd), L] for a, b in m])
            one, n = np.eye(N), np.arange(N)
            h = la.block_diag(*[np.kron(self.radial[a], one) + np.kron(one, self.radial[b]) for a, b in m])
            h = h + self.trap*np.kron(self.dipole[0][i][:, i].toarray(), np.diag(np.outer(r, r).ravel()))
            if contact and (L + odd) % 2 == 0:
                x = np.zeros((len(m), N, N, N))
                x[:, n, n, n] = np.array([self.T.g[a, b, L] for a, b in m])[:, None]
                x = x.reshape(-1, N)
                h = h + (x*self.T.c[min(L, len(self.T.c) - 1)]/(4*np.pi*self.p.a*r**2)) @ x.T
            self._pairs[key] = m, *np.linalg.eigh(h)
        return self._pairs[key]

    def _partner(self, L, odd):
        """Angular momenta of the other two nucleons for which the states with L exist."""
        l_max = self.p.l_max
        return next((a, b) for a in range(l_max + 1) for b in range(l_max + 1) if abs(a - b) <= L <= a + b and (a + b) % 2 == odd)

    def pair(self, X, t, contact=False):
        """exp(-i H_12 t) X, where the nucleons 1 and 2 interact only with the penalty, or also with the contact interaction."""
        q, N, Y = len(X), self.N, np.empty(X.shape, complex)
        matrices = {}
        for l3 in range(self.p.l_max + 1):
            for l4 in range(self.p.l_max + 1):
                for L in range(abs(l3 - l4), l3 + l4 + 1):
                    odd = (l3 + l4) % 2
                    m, e, u = self.pair_levels(L, odd, contact)
                    if (L, odd) not in matrices:
                        matrices[L, odd] = (u*np.exp(-1j*e*t)) @ u.T
                    i = np.array([self.index[a, b, l3, l4, L] for a, b in m])
                    x = X[:, i].transpose(1, 2, 3, 0, 4, 5).reshape(len(m)*N*N, -1)
                    Y[:, i] = (matrices[L, odd] @ x).reshape(len(m), N, N, q, N, N).transpose(3, 0, 1, 2, 4, 5)
        return Y

    def deuteron(self, X, t, contact=True):
        """exp(-i H_13 t) X, where the nucleons 1 and 3 interact with the contact interaction and the penalty, or only with the penalty."""
        return self.recouple(self.pair(self.recouple(X), t, contact), back=True)

    def triple_hamiltonian(self, l4, disconnected=False):
        """The Hamiltonian of the nucleons 1, 2, and 3 with its smallest and largest level for the angular momentum l4 of the nucleon 4, in the states that are antisymmetric under the exchange of the protons.

        With disconnected = True the contact interaction acts only between the nucleons 1 and 3, and all states are included.
        """
        if (l4, disconnected) not in self._triples:
            N, r, T = self.N, self.T.r, self.T
            m = np.flatnonzero(self.t[:, 3] == l4)
            one, n, size = sp.identity(N, format="csr"), np.arange(N), len(m)*N**3
            rad = [sp.csr_matrix(x) for x in self.radial]
            h = sp.block_diag([sp.kron(sp.kron(rad[a], one), one) + sp.kron(sp.kron(one, rad[b]), one) + sp.kron(sp.kron(one, one), rad[c]) for a, b, c in self.t[m, :3].tolist()], format="csr")
            x, y, z = np.indices((N,)*3).reshape(3, -1)
            h = h + self.trap*sp.kron(self.dipole[0][m][:, m], sp.diags(r[x]*r[y]))
            # the interaction of the nucleons 1 and 3. That of 2 and 3 is equal in the antisymmetric states
            v = penalty = self.trap*sp.kron(self.dipole[1][m][:, m], sp.diags(r[x]*r[z]))
            R = self.recoupling[:, m]
            lab = self.t                            # (l1, l3, l2, l4, K)
            keep = np.flatnonzero((lab[:, 3] == l4) & ((lab[:, 0] + lab[:, 1] + lab[:, 4]) % 2 == 0))
            g = T.g[lab[keep, 0], lab[keep, 1], lab[keep, 4]]
            group, first = np.unique(lab[keep][:, [2, 4]], axis=0, return_inverse=True)
            P = sp.csr_matrix((g, (first.ravel(), np.arange(len(keep)))), shape=(len(group), len(keep))) @ R[keep]       # projection onto one point, row (l2, K)
            for k in range(N):
                s = np.array([T.c[min(K, len(T.c) - 1), k] for _, K in group])/(4*np.pi*self.p.a*r[k]**2)
                point = sp.diags(((x == k) & (z == k)).astype(float))
                v = v + sp.kron(P.T @ sp.diags(s) @ P, point)
            position = np.full(self.nt, -1)
            position[m] = np.arange(len(m))
            i = np.arange(size).reshape(len(m), N, N, N)
            partner = i[position[T.swap[0][m]]].transpose(0, 2, 1, 3).ravel()
            sign = np.repeat(-T.swap[1][m], N**3)               # value of the partner in an antisymmetric state
            i = i.ravel()
            first = np.flatnonzero((i < partner) | ((i == partner) & (sign > 0)))
            column = np.arange(len(first))
            B = sp.csr_matrix((np.ones(len(first)), (first, column)), shape=(size, len(first))) + sp.csr_matrix((sign[first], (partner[first], column)), shape=(size, len(first)))
            B = (B @ sp.diags(1/np.sqrt(np.asarray(B.multiply(B).sum(axis=0)).ravel()))).tocsr()
            if disconnected:                        # the penalty of the nucleons 2 and 3 follows from that of 1 and 3 with the exchange of the protons
                P = sp.csr_matrix((-sign, (i, partner)), shape=(size, size))
                B, H = sp.identity(size, format="csr"), (h + v + P @ penalty @ P.T).tocsr()
            else:
                H = (B.T @ (h + 2*v) @ B).tocsr()
            H.eliminate_zeros()
            e = [float(eigsh(H, 1, which=w, tol=1e-3, return_eigenvectors=False)[0]) for w in ("SA", "LA")]
            margin = 0.01*(e[1] - e[0])
            self._triples[l4, disconnected] = m, B, H, (e[0] - margin, e[1] + margin)
        return self._triples[l4, disconnected]

    def triple(self, X, times, block=8, disconnected=False):
        """exp(-i H_123 t) X at the times as a generator, where X is antisymmetric under the exchange of the protons if disconnected is False. The times are increasing, and block is the number of times that are computed together."""
        N, q, start = self.N, len(X), 0.0
        parts = []
        for l4 in range(self.p.l_max + 1):
            m, B, H, bounds = self.triple_hamiltonian(l4, disconnected)
            parts.append((m, B, H, bounds, B.T @ X[:, m].transpose(1, 2, 3, 4, 0, 5).reshape(-1, q*N).astype(complex)))
        for k in range(0, len(times), block):
            part = np.asarray(times[k:k + block])
            evolved = [chebyshev(H, bounds, x, part - start) for _, _, H, bounds, x in parts]
            for i in range(len(part)):
                Y = np.empty((q, self.nt) + (N,)*4, complex)
                for (m, B, *_), x in zip(parts, evolved):
                    Y[:, m] = (B @ x[i]).reshape(len(m), N, N, N, q, N).transpose(4, 0, 1, 2, 3, 5)
                yield Y
            start, parts = part[-1], [(*y[:4], x[-1]) for y, x in zip(parts, evolved)]

    # correlators with the index (time, sink, source) -------------------------------------------------------------------

    def correlators(self, times, block=8):
        """The full correlators with weight 5, weight 3, and weight 4 (pair operator), in the normalization <F| exp(-i H t) (1 - P_12) |F>."""
        q = len(self.F)
        dot = lambda a, b: a.reshape(q, -1) @ b.reshape(q, -1).T
        A, F = self.A, self.F
        same = np.abs(self.swap_isospin(A) - A).max() < 1e-12*np.abs(A).max()               # C A = A for deuterons
        both = np.concatenate([(F - self.swap_protons(F))/2, A] + ([] if same else [self.swap_isospin(A)]))
        five, three, four = [], [], []
        for t, x in zip(times, self.triple(both, times, block)):
            u, v, w = x[:q], -self.swap_neutrons(x[q:2*q]), self.swap_isospin(x[q:2*q] if same else x[2*q:])
            r1 = -self.swap_neutrons(self.one_body(self.deuteron(A, t), -t, 0))             # U_1 A, and -P_12 gives U_2 A
            r3 = self.swap_isospin(self.one_body(self.pair(self.swap_isospin(A), t), -t, 0))        # U_3 A
            r0 = self.one_body(A, t, 3)
            five.append(2*dot(u, self.pair(v, -t) + 2*self.deuteron(w, -t) - 2*r1 - r3 + r0))
            x = self.deuteron(F, t)
            y = self.swap_protons(self.deuteron(self.swap_protons(self.one_body(x, -t, 2)), t))
            y = y + self.pair(self.one_body(x, -t, 0), t) - self.one_body(x, t, 1)
            three.append(2*dot(y, r1 - self.swap_protons(r1) + r3 - 2*r0))
            second = self.swap_protons(self.swap_neutrons(self.deuteron(A, t)))         # exp(-i H_24 t) A
            four.append(2*dot(x, self.one_body(v, -t, 0) - self.swap_protons(self.one_body(w, -t, 2)) - second))
        return np.array(five), np.array(three), np.array(four)

    def disconnected(self, times, block=8):
        """The correlators with weight 5, weight 3, and weight 4 if the contact interaction acts only in the pairs (13) and (24), so that no nucleon is exchanged between the deuterons.

        The truncation is exact without the penalty, which acts between all nucleons. Therefore, the difference from the exact disconnected correlator is the error of the truncation of the penalty. The sources have to be
        symmetric under the exchange of protons and neutrons.
        """
        F, q = self.F, len(self.F)
        if np.abs(self.swap_isospin(F) - F).max() > 1e-12*np.abs(F).max():
            raise ValueError("the sources are not symmetric under the exchange of protons and neutrons")
        dot = lambda a, b: a.reshape(q, -1) @ b.reshape(q, -1).T
        both = lambda X: self.swap_protons(self.swap_neutrons(X))
        five, three, four = [], [], []
        for t, u in zip(times, self.triple(F, times, block, True)):
            tail = lambda X: self.swap_protons(self.deuteron(self.swap_protons(X), t, False))      # exp(-i H_23 t) with the penalty
            r1 = self.swap_neutrons(self.one_body(self.deuteron(self.swap_neutrons(F), t, False), -t, 0))
            r2 = both(self.one_body(self.deuteron(F, t), -t, 0))
            r3 = self.swap_isospin(self.one_body(self.pair(F, t), -t, 0))
            r0 = self.one_body(F, t, 3)
            w = self.swap_isospin(u)
            v = self.swap_protons(self.deuteron(self.swap_protons(both(w)), -t, False))
            five.append(dot(u, self.pair(both(u), -t) + self.deuteron(w, -t) + v - r1 - r2 - r3 + r0))
            x = self.deuteron(F, t)
            y = tail(self.one_body(x, -t, 2)) + self.pair(self.one_body(x, -t, 0), t) - self.one_body(x, t, 1)
            three.append(dot(y, r1 + r2 + r3 - 2*r0))
            four.append(dot(x, self.one_body(both(u), -t, 0) + self.one_body(both(w), -t, 2) - both(x)))
        return np.array(five), np.array(three), np.array(four)
