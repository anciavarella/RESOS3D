"""Exact reference for two deuterons with total spin 2 and total orbital angular momentum zero.

The nucleons 1 and 2 are protons and the nucleons 3 and 4 are neutrons, all with spin up. The amplitudes are X[t, n1, n2, n3, n4], where t labels
the states |(l1 l2) L (l3 l4) L; 0> with even parity. All amplitudes are stored, and the antisymmetry of the protons and of the neutrons is imposed
with a projection after every application of the Hamiltonian. The interaction acts between a proton and a neutron and is diagonal in the
angular momentum K of the pair,

    <(l1 l2) L (l3 l4) L; 0 | (l1 l3) K (l2 l4) K; 0> = (-1)^(l2 + L + l3 + K) sqrt((2 L + 1)(2 K + 1)) {l1 l2 L; l4 l3 K} .

The Hamiltonian is the one of dd_propagation.py. This module is a reference in real time for the propagation of products of operators. It is a state vector
calculation and not a propagation method. No operator is truncated.
"""
import math

import numpy as np
from numba import njit, prange
from scipy.special import eval_legendre

from .angular import cg, w3j
from .basis import HBARC
from .tuning import E_DEUTERON

FACT = np.array([float(math.factorial(n)) for n in range(150)])


@njit(cache=True)
def _delta(a, b, c, F):
    return math.sqrt(F[a + b - c]*F[a - b + c]*F[-a + b + c]/F[a + b + c + 1])


@njit(cache=True)
def sixj(a, b, c, d, e, f, F=FACT):
    """The 6j symbol {a b c; d e f} for integers."""
    for x, y, z in ((a, b, c), (a, e, f), (d, b, f), (d, e, c)):
        if z < abs(x - y) or z > x + y:
            return 0.0
    s = 0.0
    low = max(a + b + c, a + e + f, d + b + f, d + e + c)
    for t in range(low, min(a + b + d + e, b + c + e + f, a + c + d + f) + 1):
        s += (-1)**t*F[t + 1]/(F[t - a - b - c]*F[t - a - e - f]*F[t - d - b - f]*F[t - d - e - c]
                               * F[a + b + d + e - t]*F[b + c + e + f - t]*F[a + c + d + f - t])
    return s*_delta(a, b, c, F)*_delta(a, e, f, F)*_delta(d, b, f, F)*_delta(d, e, c, F)


def channels(l_max):
    """The labels (l1, l2, l3, l4, L) with even parity."""
    q = range(l_max + 1)
    return np.array([(a, b, c, d, L) for a in q for b in q for c in q for d in q if (a + b + c + d) % 2 == 0
                     for L in range(max(abs(a - b), abs(c - d)), min(a + b, c + d) + 1)])


@njit(parallel=True, cache=True)
def _apply(X, Y, one, hop, ptr, cols, vals, weight):
    """The one-body terms and the penalty. ptr[q, t] is the start of the row t of the pair q with the radial factor weight[q]."""
    nt, N, nq = X.shape[0], X.shape[1], ptr.shape[0]
    size = N**4
    for t in prange(nt):
        x, y = X[t].reshape(size), Y[t].reshape(size)
        o = one[t]
        for i in range(size):
            y[i] = (o[0, i//N**3] + o[1, i//N**2 % N] + o[2, i//N % N] + o[3, i % N])*x[i]
        for s in (1, N, N*N, N**3):
            block = s*N
            for start in range(0, size, block):
                for i in range(start, start + block - s):
                    y[i] += hop*x[i + s]
                for i in range(start, start + block - s):
                    y[i + s] += hop*x[i]
        z = np.empty(size)
        for q in range(nq):
            if ptr[q, t] == ptr[q, t + 1]:
                continue
            z[:] = 0.0
            for j in range(ptr[q, t], ptr[q, t + 1]):
                v, u = vals[j], X[cols[j]].reshape(size)
                for i in range(size):
                    z[i] += v*u[i]
            w = weight[q]
            for i in range(size):
                y[i] += w[i]*z[i]


@njit(parallel=True, cache=True)
def _contact(X, Y, row_ptr, row_t, row_v, col_ptr, col_row, col_v, strength, factor):
    """The contact interaction of the nucleons 1 and 3. strength has the index (row, radius)."""
    N, nr = X.shape[1], len(row_ptr) - 1
    A = np.zeros((nr, N, N, N))
    for i in prange(nr):
        for j in range(row_ptr[i], row_ptr[i + 1]):
            x, v = X[row_t[j]], row_v[j]
            for n in range(N):
                for n2 in range(N):
                    for n4 in range(N):
                        A[i, n, n2, n4] += v*x[n, n2, n, n4]
        for n in range(N):
            A[i, n] *= factor*strength[i, n]
    for t in prange(X.shape[0]):
        y = Y[t]
        for j in range(col_ptr[t], col_ptr[t + 1]):
            a, v = A[col_row[j]], col_v[j]
            for n in range(N):
                for n2 in range(N):
                    for n4 in range(N):
                        y[n, n2, n, n4] += v*a[n, n2, n4]


@njit(parallel=True, cache=True)
def _project(X, Y, p12, s12, p34, s34, anti):
    """(1 - P_12)(1 - P_34)/4 for anti = True, and (1 + P_12 P_34)/2 for anti = False."""
    N = X.shape[1]
    for t in prange(X.shape[0]):
        a, b, c, d = X[t], X[p12[t]], X[p34[t]], X[p12[p34[t]]]
        u, v, w = -s12[t], -s34[t], s12[t]*s34[t]
        for n1 in range(N):
            for n2 in range(N):
                for n3 in range(N):
                    for n4 in range(N):
                        if anti:
                            Y[t, n1, n2, n3, n4] = 0.25*(a[n1, n2, n3, n4] + u*b[n2, n1, n3, n4] + v*c[n1, n2, n4, n3] + w*d[n2, n1, n4, n3])
                        else:
                            Y[t, n1, n2, n3, n4] = 0.5*(a[n1, n2, n3, n4] + w*d[n2, n1, n4, n3])


@njit(cache=True)
def _dipole(T, index, red, which):
    """Entries (row, column, value) of r_i . r_j with unit vectors, for the pairs which = 0: (12), 1: (34), 2: (13), and 3: (14)."""
    rows, cols, vals = [], [], []
    top = index.shape[0] - 1
    i, j = ((0, 1), (2, 3), (0, 2), (0, 3))[which]
    for t in range(len(T)):
        x = T[t]
        for di in (-1, 1):
            for dj in (-1, 1):
                y = x.copy()
                y[i] += di
                y[j] += dj
                if min(y[i], y[j]) < 0 or max(y[i], y[j]) > top:
                    continue
                e = red[x[i], y[i]]*red[x[j], y[j]]
                L = x[4]
                if which < 2:
                    k = index[y[0], y[1], y[2], y[3], L]
                    if k >= 0:
                        rows.append(t)
                        cols.append(k)
                        vals.append((-1)**(y[i] + x[j] + L)*sixj(L, x[j], x[i], 1, y[i], y[j])*e)
                    continue
                for M in range(max(L - 1, 0), L + 2):
                    k = index[y[0], y[1], y[2], y[3], M] if M < index.shape[4] else -1
                    if k < 0:
                        continue
                    root = (2*L + 1)*(2*M + 1)
                    a = (-1)**(x[0] + x[1] + M + 1)*sixj(x[0], L, x[1], M, y[0], 1)
                    if which == 2:
                        b = (-1)**(x[2] + x[3] + M + 1)*sixj(x[2], L, x[3], M, y[2], 1)
                    else:
                        b = (-1)**(x[2] + y[3] + L + 1)*sixj(x[3], L, x[2], M, y[3], 1)
                    rows.append(t)
                    cols.append(k)
                    vals.append(-a*b*e*math.sqrt(root))
    return np.array(rows), np.array(cols), np.array(vals)


@njit(cache=True)
def _recoupling(T, g, top):
    """Entries (row, t, value) of the projection of the nucleons 1 and 3 onto one point, where the row is (K, l2, l4)."""
    rows, ts, vals = [], [], []
    for t in range(len(T)):
        a, b, c, d, L = T[t]
        for K in range(max(abs(a - c), abs(b - d)), min(a + c, b + d) + 1):
            if (a + c + K) % 2 == 0:
                r = (-1)**(b + L + c + K)*math.sqrt((2*L + 1)*(2*K + 1))*sixj(a, b, L, d, c, K)
                rows.append((K*(top + 1) + b)*(top + 1) + d)
                ts.append(t)
                vals.append(r*g[a, c, K])
    return np.array(rows), np.array(ts), np.array(vals)


def _csr(rows, cols, vals, n):
    order = np.argsort(rows, kind="stable")
    return np.searchsorted(rows[order], np.arange(n + 1)), cols[order], vals[order]


@njit(parallel=True, cache=True)
def _product_state(T, left, right, out):
    """The state sum_K left_K(l1, l3; n1, n3, q) right_K(l2, l4; n2, n4, q) with both pairs coupled to K, in the basis of T.

    left and right have the index (K, l, l', n, n', q)."""
    N, nk = left.shape[3], left.shape[0]
    for t in prange(len(T)):
        a, b, c, d, L = T[t]
        for K in range(max(abs(a - c), abs(b - d)), min(a + c, b + d, nk - 1) + 1):
            if (a + c + K) % 2:
                continue
            r = (-1)**(b + L + c + K)*math.sqrt((2*L + 1)*(2*K + 1))*sixj(a, b, L, d, c, K)
            for n1 in range(N):
                for n3 in range(N):
                    for q in range(left.shape[5]):
                        x = r*left[K, a, c, n1, n3, q]
                        for n2 in range(N):
                            for n4 in range(N):
                                out[t, n1, n2, n3, n4] += x*right[K, b, d, n2, n4, q]


class TwoDeuterons:
    """The Hamiltonian with the coupling c[L, n] of 3S1, where the last row is used for the larger L as in dd_propagation.py."""

    def __init__(self, p, c):
        if p.n_nucleons != 4 or p.r_0 is not None:
            raise ValueError("four nucleons without one pion exchange are required")
        self.p, self.T, N, l_max = p, channels(p.l_max), p.n_r, p.l_max
        T, nt = self.T, len(self.T)
        self.r = r = p.a*np.arange(1, N + 1)
        self.shape, self.dim = (nt, N, N, N, N), nt*N**4
        index = np.full((l_max + 1,)*4 + (2*l_max + 1,), -1)
        index[tuple(T.T)] = np.arange(nt)
        kin, trap = HBARC**2/(2*p.m_n), p.m_n*p.omega**2/(2*4*HBARC**2)
        self.one = 2*kin/p.a**2 + trap*r**2 + kin*(T[:, :4]*(T[:, :4] + 1.0))[..., None]/r**2
        self.hop = -kin/p.a**2
        red = np.array([[(-1)**a*math.sqrt((2*a + 1)*(2*b + 1))*w3j(a, 1, b, 0, 0, 0) for b in range(l_max + 1)] for a in range(l_max + 1)])
        parts = [_csr(*_dipole(T, index, red, q), nt) for q in range(4)]
        start = np.cumsum([0] + [len(x[1]) for x in parts])
        self.ptr = np.array([x[0] + s for x, s in zip(parts, start)])
        self.cols, self.vals = (np.concatenate([x[i] for x in parts]) for i in (1, 2))
        n = np.indices((N,)*4).reshape(4, -1)
        self.weight = 2*trap*np.array([r[n[i]]*r[n[j]] for i, j in ((0, 1), (2, 3), (0, 2), (0, 3))])
        self.g = np.array([[[math.sqrt((2*a + 1)*(2*b + 1)/(2*K + 1))*cg(a, 0, b, 0, K, 0) for K in range(2*l_max + 1)]
                            for b in range(l_max + 1)] for a in range(l_max + 1)])
        entries = _recoupling(T, self.g, l_max)
        used, rows = np.unique(entries[0], return_inverse=True)
        self.K, self.l2, self.l4 = used//(l_max + 1)**2, used//(l_max + 1) % (l_max + 1), used % (l_max + 1)
        self.by_row = _csr(rows, entries[1], entries[2], len(used))
        self.by_t = _csr(entries[1], rows, entries[2], nt)
        self.set_coupling(c)
        self.work = None
        a, b, x, y, L = T.T
        self.swap = (index[b, a, x, y, L], (-1.0)**(a + b + L), index[a, b, y, x, L], (-1.0)**(x + y + L))

    def set_coupling(self, c):
        self.c = np.asarray(c, float)
        self.strength = self.c[np.minimum(self.K, len(self.c) - 1)]/(4*np.pi*self.p.a*self.r**2)

    def apply(self, x, disconnected=False, out=None):
        """H x for an antisymmetric x. With disconnected=True only the pairs (13) and (24) interact, and x is symmetric under the exchange of both.

        The equivalent pairs of a proton and a neutron are obtained with the projection, so that one or two of them are computed.
        """
        if self.work is None:                   # one array is kept, since new arrays of this size are slow
            self.work = np.empty(self.shape)
        X, Y = np.ascontiguousarray(x, float).reshape(self.shape), self.work
        w = self.weight.copy()
        w[2:] *= 2
        if not disconnected:
            w[2] *= 2
        n = 4 if disconnected else 3
        _apply(X, Y, self.one, self.hop, self.ptr[:n], self.cols, self.vals, w)
        _contact(X, Y, *self.by_row, *self.by_t, self.strength, 2.0 if disconnected else 4.0)
        return self.project(Y, not disconnected, out).reshape(np.shape(x))

    def project(self, x, antisymmetric=True, out=None):
        X = np.ascontiguousarray(x, float).reshape(self.shape)
        Y = np.empty(self.shape) if out is None else out.reshape(self.shape)
        _project(X, Y, *self.swap, antisymmetric)
        return Y.reshape(np.shape(x))

    # sources -----------------------------------------------------------------------------------------

    def multipoles(self, F, n_theta=120):
        """F_K(r, r') of F(x, y) = sum_K F_K Y_KM(x) Y*_KM(y) for the function F(r, r', cos) of the points of the two pairs."""
        z, w = np.polynomial.legendre.leggauss(n_theta)
        r = self.r
        values = F(r[:, None, None], r[None, :, None], z)
        return np.array([2*np.pi*values @ (w*eval_legendre(K, z)) for K in range(2*self.p.l_max + 1)])

    def source(self, F_K):
        """The state with the nucleons 1 and 3 at x and the nucleons 2 and 4 at y with the function F_K of multipoles, times both couplings.

        The result is symmetric under the exchange of the two pairs and is not antisymmetric.
        """
        c = self.c[np.minimum(np.arange(len(F_K)), len(self.c) - 1)]
        out, n = np.zeros(self.shape), np.arange(self.p.n_r)
        ptr, ts, v = self.by_row
        for i, (K, b, d) in enumerate(zip(self.K, self.l2, self.l4)):
            S = F_K[K]*np.outer(c[K], c[K])*(-1)**K*math.sqrt(2*K + 1)*self.g[b, d, K]/(4*np.pi)
            for j in range(ptr[i], ptr[i + 1]):
                out[ts[j]][n[:, None], n, n[:, None], n] += v[j]*S
        return out.ravel()

    def deuterons(self, energy=None, kinetic=True, normalize=True):
        """The states of two nucleons that replace the pair at one point, with the index (K, l, l', n, n', m) for the pair at the radius r_m.

        The wavefunction of a pair with the total momentum P is (E - H_0)^-1 F applied to the pair at one point, with E = energy + P^2/(4 m), where energy is
        that of the deuteron and H_0 is the kinetic energy of the two nucleons. This is the wavefunction of the deuteron, since F, the coupling times the amplitude at one point, is a plane wave.
        Therefore, the coupling does not appear in this state. P^2/(4 m) is diagonal in the
        eigenstates of the radial lattice for the mass 2 m and the angular momentum K. The penalty is not included. With kinetic=False the energy
        does not depend on P. With normalize=True these states of the pair are made orthonormal for each K with the inverse
        square root of their overlap matrix. For a finite l_max and near the wall states with different P are not orthogonal, and without this step the norm of the sources depends on the
        distance of the pairs. The factor sqrt(4 pi a) gives the measure of the position of the pair, so that Z in dd_estimator.py is one for a deuteron without lattice errors.
        """
        p, N, l_max, r = self.p, self.p.n_r, self.p.l_max, self.r
        energy = E_DEUTERON if energy is None else energy
        kin = HBARC**2/(2*p.m_n)
        hop = (2*np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))/p.a**2
        one = [np.linalg.eigh(kin*(hop + np.diag(x*(x + 1)/r**2))) for x in range(2*l_max + 1)]
        out = np.zeros((2*l_max + 1, l_max + 1, l_max + 1, N, N, N))        # first in the eigenstates of H_0 and of P^2
        for K in range(2*l_max + 1):
            e, w = one[K][0]/2, one[K][1]                       # the pair has the mass 2 m
            for a in range(l_max + 1):
                for b in range(abs(K - a), min(l_max, K + a) + 1):
                    if (a + b + K) % 2:
                        continue
                    (ea, ua), (eb, ub) = one[a], one[b]
                    x = np.einsum('ni,nj,nq->ijq', ua, ub, w/r[:, None])
                    x /= energy + (e if kinetic else 0*e) - ea[:, None, None] - eb[None, :, None]
                    out[K, a, b] = self.g[a, b, K]*x
            if normalize:
                x = out[K].reshape(-1, N)
                s = np.linalg.norm(x, axis=0)
                e, u = np.linalg.eigh((x/s).T @ (x/s))
                out[K] = np.sqrt(4*np.pi*p.a)*(x/s @ (u/np.sqrt(e)) @ u.T).reshape(out[K].shape)
            for a, b in np.argwhere(np.any(out[K], axis=(2, 3, 4))):
                out[K, a, b] = np.einsum('ni,mj,ijq,sq->nms', one[a][1], one[b][1], out[K, a, b], w*r[:, None], optimize=True)
        return out

    def deuteron_source(self, F_K, pairs):
        """The state of source with every pair at one point replaced by the state pairs of deuterons, and without the couplings. It has the same symmetry."""
        weight = np.array([F*(-1)**K*math.sqrt(2*K + 1)/(4*np.pi) for K, F in enumerate(F_K)])
        out = np.zeros(self.shape)
        _product_state(self.T, np.ascontiguousarray(np.einsum('kabnmi,kij->kabnmj', pairs, weight, optimize=True)), pairs, out)
        return out.ravel()

    def points(self, functions):
        """The states source(F_K) of several functions as (indices, values), where the rows of values are the functions."""
        states = []
        for F_K in functions:
            x = self.source(F_K)
            i = np.flatnonzero(x)
            states.append((i, x[i]))
        rows = np.unique(np.concatenate([i for i, _ in states]))
        values = np.zeros((len(states), len(rows)))
        for q, (i, x) in enumerate(states):
            values[q, np.searchsorted(rows, i)] = x
        return rows, values
