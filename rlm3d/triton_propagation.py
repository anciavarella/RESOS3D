"""The triton with the operator propagation (Stage 11).

The operator O annihilates three nucleons at one point with the center of mass in the 0s state, and <0| O(t) O^dag(0) |0> is
computed with the Trotter circuit in the sector M_L = 0, S_z = 1/2, T_z = -1/2 of three nucleons. The Hamiltonian contains the couplings
C(L, r_n) in 3S1 and 1S0, the center-of-mass penalty, and the three-body interaction D(r_n).

The three-body interaction is a sum of projectors at each radius, since the states of three nucleons at one point are labeled by
their angular momentum. Its exponential is applied exactly between the two halves of the Trotter step (form "exact"). The
alternative is one rotation for each fermion term with six operators (form "terms").

The angular momenta can be restricted to a set that depends on the radius (allowed in pair_coupling.py). The terms that contain other
modes are then removed.
"""
import math
from itertools import combinations

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import sph_harm_y

from .angular import gpair, orbitals
from .basis import HBARC
from .hamiltonian import (REL_TOL, FermionTerm, assemble, different_radii_terms, one_body_terms, penalty_matrix, same_radius_terms,
                          spin_operators)
from .prop_numba import Compiled, NucleonBasis, _step, propagate
from .records import TruncationRecord
from .trotter import symmetric_order, two_body_groups

KINDS = (0, 1, 3)       # p up, n up, and n down


def contact_matrix(p, n, c_t, c_s):
    """V^{n n} of the contact interaction in MeV with the couplings c[L] of 3S1 and 1S0 (c[l_max] for L > l_max)."""
    o = orbitals(p.l_max)
    one, ss = spin_operators()
    V = 0
    for L in range(2*p.l_max + 1):
        g2 = 0
        for M in range(-L, L + 1):
            g = np.array([[gpair(*x, *y, L, M) for y in o] for x in o])
            g2 = g2 + np.einsum('ab,cd->abcd', g, g)
        q = min(L, p.l_max)
        V = V + assemble(g2, (c_t[q]*(3*one + ss) + c_s[q]*(one - ss))/4, one)
    return V/(p.a*p.radius(n)**2)


def point_vectors(l_max, M):
    """Triples of orbitals with the total M, and their amplitudes in the orthogonal states of three nucleons at one point.

    The result is (triples, v) with sum_k v[i, k] v[j, k] = int dOmega (Y Y Y)_i (Y Y Y)_j^*, and the columns of v are orthogonal.
    """
    l, m = np.array(orbitals(l_max)).T
    q = np.arange(len(l))
    t = np.array(np.meshgrid(q, q, q, indexing='ij')).reshape(3, -1).T
    t = t[m[t].sum(axis=1) == M]
    x, w = np.polynomial.legendre.leggauss(3*l_max + 2)
    Y = np.array([sph_harm_y(int(a), int(b), np.arccos(x), 0.0).real for a, b in zip(l, m)])
    v = np.prod([Y[t[:, i]] for i in range(3)], axis=0)*np.sqrt(2*np.pi*w)
    e, u = np.linalg.eigh(v.T @ v)
    return t, v @ u[:, e > 1e-12*e[-1]]


def _sorted_modes(p, n, kinds, triples):
    """Sorted modes of c^dag c^dag c^dag for the kinds and the orbitals at the radius n, and the sign of the order."""
    modes = (n - 1)*p.modes_per_radius + 4*triples + np.array(kinds)
    order = np.argsort(modes, axis=1)
    sign = np.linalg.det(np.eye(3)[order]).round()
    return np.take_along_axis(modes, order, axis=1), sign


def three_body_terms(p, d_3, kinds=None, M_values=None, mask=None):
    """Fermion terms of int d^3r D(r) sum (psi^dag)^3 psi^3 over the four sets of three different components.

    The sets of kinds and the total M can be restricted to those of one sector.
    """
    terms = []
    for M in range(-3*p.l_max, 3*p.l_max + 1) if M_values is None else M_values:
        t, v = point_vectors(p.l_max, M)
        W = v @ v.T
        for n in range(1, p.n_r + 1):
            strength = d_3[n - 1]/(p.a**2*p.radius(n)**4)
            for K in combinations(range(4), 3) if kinds is None else [kinds]:
                modes, sign = _sorted_modes(p, n, K, t)
                use = np.ones(len(t), bool) if mask is None else mask[modes].all(axis=1)
                by = np.flatnonzero(use)[np.lexsort(modes[use].T[::-1])]
                w = strength*W[np.ix_(by, by)]*np.outer(sign[by], sign[by])
                states = [tuple(x) for x in modes[by].tolist()]
                rows, cols = np.nonzero(np.triu(np.abs(w) > REL_TOL*np.abs(w).max(initial=0.0)))
                terms += [FermionTerm(float(w[i, j]), states[i], states[j]) for i, j in zip(rows.tolist(), cols.tolist())]
    return terms


class TritonPropagation:
    """The basis, the source, and the Trotter step for the couplings contact = (C_3S1[L, n], C_1S0[L, n]) and D[n]."""

    def __init__(self, p, contact, d_3, allowed=None):
        self.p, self.d_3 = p, np.broadcast_to(np.asarray(d_3, float), p.n_r)
        d = p.modes_per_radius
        l = np.repeat([x for x, _ in orbitals(p.l_max)], 4)
        self.mask = np.ones(p.n_modes, bool) if allowed is None else np.concatenate([allowed[n][l] for n in range(p.n_r)])
        self.basis = B = NucleonBasis(p, KINDS, mask=self.mask)
        unit, two = penalty_matrix(p, 1, 1), []
        for n in range(1, p.n_r + 1):
            V = contact_matrix(p, n, *(np.asarray(c)[:, n - 1] for c in contact)) + unit*n**2
            two += self._keep(same_radius_terms(V, (n - 1)*d))
            for k in range(n + 1, p.n_r + 1):
                two += self._keep(different_radii_terms(unit*n*k, (n - 1)*d, (k - 1)*d))
        self.one_body, self.two_body = self._keep(one_body_terms(p)), two
        # three nucleons at one point in the sector: the rows of the states, the orthonormal vectors, and the energies
        t, v = point_vectors(p.l_max, 0)
        self.point = []
        for n in range(1, p.n_r + 1):
            modes, sign = _sorted_modes(p, n, KINDS, t)
            use = self.mask[modes].all(axis=1)
            u = sign[use, None]*v[use]
            e, w = np.linalg.eigh(u.T @ u)
            e, w = e[e > 1e-12*e[-1]], w[:, e > 1e-12*e[-1]]
            rows = np.array([B.index(x) for x in modes[use]])
            self.point.append((rows, u @ w/np.sqrt(e), self.d_3[n - 1]*e/(p.a**2*p.radius(n)**4)))
        self._vectors = t, v

    def _keep(self, terms):
        return [t for t in terms if self.mask[list(t.cre + t.ann)].all()]

    def three_body(self):
        """The fermion terms of the three-body interaction in the sector."""
        return three_body_terms(self.p, self.d_3, KINDS, (0,), self.mask)

    def source(self):
        """Normalized state of three nucleons at one point with the center of mass in the 0s state and L = 0."""
        p = self.p
        b2 = HBARC**2/(3*p.m_n*p.omega)
        l, m = np.array(orbitals(p.l_max)).T
        t = self._vectors[0]
        x, w = np.polynomial.legendre.leggauss(3*p.l_max + 2)
        Y = np.array([sph_harm_y(int(a), int(b), np.arccos(x), 0.0).real for a, b in zip(l, m)])
        angular = np.prod([Y[t[:, i]] for i in range(3)], axis=0) @ w
        out = np.zeros(self.basis.dim)
        for n in range(1, p.n_r + 1):
            modes, sign = _sorted_modes(p, n, KINDS, t)
            use = self.mask[modes].all(axis=1)
            r = p.radius(n)
            out[self.point[n - 1][0]] = (sign*angular)[use]*math.exp(-r**2/(2*b2))/r
        return out/np.linalg.norm(out)

    def hamiltonian(self):
        """Sparse Hamiltonian of the sector."""
        return self.basis.hamiltonian(self.one_body + self.two_body + self.three_body())

    def compile(self, dt, form="exact"):
        """The arrays of the step for propagate. In the form exact these are the two halves and the phases of the projectors."""
        h1, h2 = [[t] for t in self.one_body], two_body_groups(self.two_body)
        if form == "terms":
            return self.basis.compile(symmetric_order(h1, h2 + two_body_groups(self.three_body()), dt))
        if form != "exact":
            raise ValueError("form has to be exact or terms")
        left = self.basis.compile([(f, dt/2) for f in h1 + h2])
        right = Compiled(*(x[::-1].copy() for x in left[:4]), *left[4:])        # the terms of one group commute
        return left, right, [np.exp(-1j*dt*e) - 1 for _, _, e in self.point]

    def rotations(self, step):
        """Number of rotations of two amplitudes in one step, and the number of products for the projectors."""
        if isinstance(step, Compiled):
            return step.rotations, 0
        return step[0].rotations + step[1].rotations, sum(2*u.size for _, u, _ in self.point)

    def propagate(self, step, source, n_steps, delta=0.0):
        """Correlators <v| U^k |v> for k = 0, ..., n_steps and the truncation record, as propagate in prop_numba.py."""
        if isinstance(step, Compiled):
            c, record = propagate(step, source, n_steps, delta)
            return c[:, 0], record
        left, right, phases = step
        y = np.asarray(source, complex).copy()
        x, rec, record = y.view(float).reshape(-1, 2), np.zeros(3), TruncationRecord()
        out, record.peak_rows = [source @ y], np.count_nonzero(y)
        for _ in range(n_steps):
            _step(x, *left, delta**2, rec)
            for (rows, u, _), f in zip(self.point, phases):
                z = y[rows]
                z += u @ (f*(u.T @ z))
                if delta > 0:
                    small = (np.abs(z) < delta) & (z != 0)
                    rec += [small.sum(), np.abs(z[small]).sum(), (np.abs(z[small])**2).sum()]
                    z[small] = 0
                y[rows] = z
            _step(x, *right, delta**2, rec)
            out.append(source @ y)
            record.peak_rows = max(record.peak_rows, np.count_nonzero(y))
        record.n_delta, record.abs_delta, record.weight_delta = int(rec[0]), rec[1], rec[2]
        record.final_rows = np.count_nonzero(y)
        return np.array(out), record


def levels(c, dt, tol=1e-9):
    """Energies and weights from the correlator c(k dt) for k = 0, ..., K, sorted by the energy.

    The states U^k |v> for k < K are used as a basis, in which the overlaps and the matrix elements of U are values of the
    correlator with c(-t) = c(t)^*. Directions with a norm below tol times the largest one are removed. The energies are
    determined modulo 2 pi/dt, so the spectrum has to be in the interval between -pi/dt and pi/dt.
    """
    c = np.asarray(c)
    K = len(c) - 1
    both = np.concatenate([c[:0:-1].conj(), c])         # the index K + k contains c(k dt)
    q = np.arange(K)[None, :] - np.arange(K)[:, None]
    e, u = np.linalg.eigh(both[K + q])
    keep = e > tol*e[-1]
    w = u[:, keep]/np.sqrt(e[keep])
    z, x = np.linalg.eig(w.conj().T @ both[K + q + 1] @ w)
    first = (both[K - np.arange(K)].conj() @ w) @ x      # <v| applied to the eigenstates
    weight = np.abs(first)**2/np.sum(np.abs(x)**2, axis=0)
    energy = -np.angle(z)/dt
    by = np.argsort(energy)
    return energy[by], weight[by]


def exact_correlator(T, source, times, steps=250):
    """<v| exp(-i H t) |v> for the vector v of ThreeNucleons, from Lanczos steps with complete orthogonalization.

    The levels with a weight and their weights are also returned.
    """
    v = T.antisymmetrize(source).ravel()
    v = v/np.linalg.norm(v)
    Q, alpha, beta = [v], [], []
    for _ in range(min(steps, T.dim)):
        w = T.antisymmetrize(T.apply(Q[-1]))
        alpha.append(Q[-1] @ w)
        A = np.array(Q)
        for _ in range(2):
            w = w - A.T @ (A @ w)
        beta.append(np.linalg.norm(w))
        if beta[-1] < 1e-9*abs(np.array(alpha)).max():
            break
        Q.append(w/beta[-1])
    e, u = eigh_tridiagonal(np.array(alpha), np.array(beta[:len(alpha) - 1]))
    keep = u[0]**2 > 1e-14      # steps after the end of the space of v give levels without weight
    e, w = e[keep], u[0, keep]**2
    return np.exp(-1j*np.outer(times, e)) @ w, e, w
