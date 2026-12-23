"""Propagation of the product of four annihilation operators for two deuterons with total spin 2.

The operator O contains two pairs of a proton and a neutron with spin up, each at one point, with the wavefunction phi(R) j_0(k rho) of factorized.py
and the coupling C(L, r_n) of both pairs. <0| O(t) is propagated as one sum of products c c c c with the engine of prop_numba.py, and the only truncation is the
cutoff delta. The connected correlator is the difference

    <0| O(t) O^dag |0> - 2 <S| U_12(t) U_34(t) |S>,

where S is the amplitude of the two pairs before the antisymmetrization. For omega = 0 the second term is obtained from separate evolutions of two operators
c c with the same Trotter step, and it is not truncated. It can also be propagated in the space of four nucleons with the same cutoff (disconnected=True),
where the nucleons of the second pair have spin down, so that they are distinguishable from those of the first pair.
"""
from itertools import permutations

import numpy as np
from scipy.linalg import expm
from scipy.special import eval_legendre

from .angular import gpair, orbitals
from .hamiltonian import different_radii_terms, one_body_terms, penalty_matrix, same_radius_terms
from .nd_propagation import pair_contact
from .prop_numba import NucleonBasis, propagate
from .trotter import symmetric_order, two_body_groups

UP, DOWN = (0, 1), (2, 3)            # proton and neutron with spin up, and with spin down


def interaction_terms(p, c, blocks):
    """The contact interaction inside of each block of species and the penalty between all species. c has the index (L, radius)."""
    d = p.modes_per_radius
    kind = np.arange(d) % 4
    use = np.isin(kind, [k for block in blocks for k in block])
    inside = sum(np.einsum('a,b,c,d->abcd', *[np.isin(kind, block)]*4) for block in blocks)
    unit = penalty_matrix(p, 1, 1)*np.einsum('a,b,c,d->abcd', *[use]*4)
    terms = []
    for n in range(1, p.n_r + 1):
        terms += same_radius_terms(pair_contact(p, n, c[:, n - 1])*inside + unit*n**2, (n - 1)*d)
        for m in range(n + 1, p.n_r + 1) if p.omega else ():
            terms += different_radii_terms(unit*n*m, (n - 1)*d, (m - 1)*d)
    return terms


def pair_source(p, c, k=0.2, b=4.0, n_theta=40):
    """The amplitude S[n, a, b, n', c, d] of two pairs at the radii n and n', where a, b, c, and d are the orbitals of p1, n1, p2, and n2.

    b is the width of the center of mass in fm. The norm is one.
    """
    o, r = orbitals(p.l_max), p.a*np.arange(1, p.n_r + 1)
    x, w = np.polynomial.legendre.leggauss(n_theta)
    plus, minus = (r[:, None, None]**2 + r[None, :, None]**2 + s*2*r[:, None, None]*r[None, :, None]*x for s in (1, -1))
    F = np.exp(-plus/(8*b**2))*np.sinc(k*np.sqrt(np.maximum(minus, 0))/np.pi)
    out = 0
    for L in range(2*p.l_max + 1):
        F_L = 2*np.pi*F @ (w*eval_legendre(L, x))                   # F = sum F_L Y_LM(x) Y_LM^*(y)
        c_L = c[min(L, p.l_max)]
        g = {M: np.array([[gpair(*u, *v, L, M) for v in o] for u in o]) for M in range(-L, L + 1)}
        angular = sum((-1)**M*np.einsum('ab,cd->abcd', g[M], g[-M]) for M in g)
        out = out + np.einsum('nm,abcd->nabmcd', F_L*np.outer(c_L, c_L), angular)
    return out/np.linalg.norm(out)


class DeuteronPairs:
    """The basis, the source, and the Trotter step of four nucleons. p.n_nucleons has to be 4 for omega > 0."""

    def __init__(self, p, c, S, disconnected=False):
        if p.omega and p.n_nucleons != 4:
            raise ValueError("the penalty requires n_nucleons = 4")
        self.p, d = p, p.modes_per_radius
        self.blocks = (UP, DOWN) if disconnected else (UP,)
        kinds = [k for block in self.blocks for k in block]
        mask = np.isin(np.arange(p.n_modes) % 4, kinds)
        self.basis = NucleonBasis(p, (*UP, *DOWN) if disconnected else (*UP, d, d + 1), mask=mask)
        self.one_body = [t for t in one_body_terms(p) if t.cre[0] % 4 in kinds]
        self.two_body = interaction_terms(p, c, self.blocks)
        self.source = self.vector(S)*(np.sqrt(2) if disconnected else 1)

    def vector(self, S):
        """The state of sum S p1^dag n1^dag p2^dag n2^dag |0> for the amplitude of pair_source."""
        s = self.basis.states.astype(np.int64)
        kind, orbital, n = s % 4, (s//4) % (self.p.l_max + 1)**2, s//self.p.modes_per_radius
        first, second = self.blocks[0], self.blocks[-1]
        out = np.zeros(len(s))
        for q in permutations(range(4)):
            sign = round(np.linalg.det(np.eye(4)[list(q)]))
            a, b, c, d = q
            use = (kind[:, a] == first[0]) & (kind[:, b] == first[1]) & (kind[:, c] == second[0]) & (kind[:, d] == second[1])
            i = np.flatnonzero(use & (n[:, a] == n[:, b]) & (n[:, c] == n[:, d]))
            out[i] += sign*S[n[i, a], orbital[i, a], orbital[i, b], n[i, c], orbital[i, c], orbital[i, d]]
        return out

    def step(self, dt):
        """The compiled symmetric step in the grouped form."""
        return self.basis.compile(symmetric_order([[t] for t in self.one_body], two_body_groups(self.two_body), dt))

    def hamiltonian(self):
        return self.basis.hamiltonian(self.one_body + self.two_body)

    def correlator(self, compiled, n_steps, delta=0.0, cut="rotation"):
        """The correlator at every step, the numbers of nonzero coefficients, and the removed weight divided by the norm.

        delta is relative to the norm of the source. With cut="rotation" the cutoff is applied to the two changed coefficients after every rotation, and with
        cut="step" it is applied to all coefficients after every Trotter step.
        """
        norm = self.source @ self.source
        small, rows, removed = delta*np.sqrt(norm), [], [0.0]
        start = self.source
        if cut == "step":
            start = np.where(np.abs(start) < small, 0, start)
            removed[0] = norm - start @ start

        def after(k, y, record):
            if cut == "step" and delta > 0:
                size = np.abs(y)
                drop = (size < small) & (size > 0)
                removed[0] += np.sum(size[drop]**2)
                y[drop] = 0
            rows.append(np.count_nonzero(y))
        out, record = propagate(compiled, start, n_steps, small if cut == "rotation" else 0.0, sinks=self.source, after_step=after)
        return out[:, 0], np.array(rows), (record.weight_delta + removed[0])/norm


def separate_pairs(p, c, S, dt, n_steps, exact=False):
    """The disconnected correlator for omega = 0 from separate evolutions of two operators c c.

    The Trotter step is that of DeuteronPairs. With exact=True the evolution is continuous in time.
    """
    if p.omega:
        raise ValueError("the penalty couples the two pairs")
    d = (p.l_max + 1)**2
    m = np.array([m for _, m in orbitals(p.l_max)])
    one, two = [t for t in one_body_terms(p) if t.cre[0] % 4 in UP], interaction_terms(p, c, (UP,))
    mask = np.isin(np.arange(p.n_modes) % 4, UP)
    n, a, b = (x.ravel() for x in np.meshgrid(np.arange(p.n_r), np.arange(d), np.arange(d), indexing='ij'))
    P = S.reshape(len(n), len(n))
    U, points = {}, {}
    for M in range(-2*p.l_max, 2*p.l_max + 1):
        q = np.flatnonzero(m[a] + m[b] == M)
        proton, neutron = (n[q]*d + a[q])*4, (n[q]*d + b[q])*4 + 1
        B = NucleonBasis(p, sorted((proton[0], neutron[0])), mask=mask)
        if exact:
            step = expm(-1j*dt*B.hamiltonian(one + two).toarray())
        else:
            compiled = B.compile(symmetric_order([[t] for t in one], two_body_groups(two), dt))
            columns = []
            for i in range(B.dim):
                propagate(compiled, np.eye(1, B.dim, i)[0], 1, after_step=lambda k, y, record: columns.append(y.copy()))
            step = np.array(columns).T
        rows = np.array([B.index(sorted(x)) for x in zip(proton, neutron)])
        E = np.zeros((B.dim, len(q)))
        E[rows, np.arange(len(q))] = np.where(proton < neutron, 1, -1)
        U[M], points[M] = (step, E), q
    y, out = {M: E.astype(complex) for M, (_, E) in U.items()}, []
    for k in range(n_steps + 1):
        W = {M: U[M][1].T @ y[M] for M in U}
        out.append(2*sum(np.sum(X*(W[M] @ X @ W[-M].T)) for M in U for X in [P[np.ix_(points[M], points[-M])]]))
        y = {M: U[M][0] @ y[M] for M in U}
    return np.array(out)
