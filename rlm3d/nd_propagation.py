"""The correlators of the neutron and the deuteron in the quartet channel with the fast engine (Stage 13).

The sector contains one proton and two neutrons with spin up, so that S_z = 3/2 and only the pair 3S1 interacts. The operator
O_k annihilates the pair at the point x and the neutron at y with the function C F_k of nd_estimator.py, and <0| O_k(t) O_q^dag(0) |0>
is computed with the Trotter circuit. In the disconnected correlator the neutron outside of the pair is distinguishable. It is
stored in the modes of the neutron with spin down, and the contact interaction acts only between the other two nucleons.

The coupling C(L, r_n) depends on the angular momentum L of the pair about the origin. Pairs with L up to 2 l_max appear in the
sector, and the coupling of l_max is used for L > l_max. These pairs do not couple to the sources without the error of dt.
"""
import numpy as np

from .angular import gpair, orbitals, w3j
from .hamiltonian import assemble, different_radii_terms, one_body_terms, penalty_matrix, same_radius_terms, spin_operators
from .prop_numba import NucleonBasis
from .trotter import symmetric_order, two_body_groups

PROTON, NEUTRON, SPECTATOR = 0, 1, 3        # p up, n up, and n down as the index of (s_z, t_z)


def pair_contact(p, n, c):
    """V^{n n} of the contact interaction in 3S1 with the coupling c[L] for the angular momentum L of the pair, in MeV."""
    o = orbitals(p.l_max)
    V = 0
    for L in range(2*p.l_max + 1):
        for M in range(-L, L + 1):
            g = np.array([[gpair(*x, *y, L, M) for y in o] for x in o])
            V = V + c[min(L, p.l_max)]*np.einsum('ab,cd->abcd', g, g)
    one, ss = spin_operators()
    return assemble(V/(p.a*p.radius(n)**2), (3*one + ss)/4, one)


def interaction_terms(p, c, disconnected=False):
    """The terms of the contact interaction and of the penalty for the modes of the sector. c has the index (L, radius)."""
    d = p.modes_per_radius
    third = SPECTATOR if disconnected else NEUTRON
    kinds = {PROTON, NEUTRON, third}
    unit, kind = penalty_matrix(p, 1, 1), np.arange(d) % 4
    pair = (kind == PROTON) | (kind == NEUTRON)
    inside = np.einsum('a,b,c,d->abcd', *[pair]*4)
    terms = []
    for n in range(1, p.n_r + 1):
        terms += same_radius_terms(pair_contact(p, n, c[:, n - 1])*inside + unit*n**2, (n - 1)*d)
        for m in range(n + 1, p.n_r + 1):
            terms += different_radii_terms(unit*n*m, (n - 1)*d, (m - 1)*d)
    return [t for t in terms if all(j % 4 in kinds for j in t.cre + t.ann)]


class QuartetPropagation:
    """The basis, the sources, and the Trotter step for the parameters and the sources of a NeutronDeuteron."""

    def __init__(self, N, disconnected=False):
        p, self.disconnected = N.p, disconnected
        self.p, self.third = p, SPECTATOR if disconnected else NEUTRON
        d = p.modes_per_radius
        self.basis = NucleonBasis(p, (PROTON, NEUTRON, self.third + (0 if disconnected else d)))
        self.terms = [t for t in one_body_terms(p) if t.cre[0] % 4 in (PROTON, NEUTRON, self.third)]
        self.two_body = interaction_terms(p, N.c, disconnected)
        self.sources = np.array([self.vector(v.reshape(N.T.shape), N.T.t) for v in N.sources])

    def vector(self, v, triples):
        """The state of the interpolating operator from the amplitudes v[n1, n2, n3, t, 0] of NeutronDeuteron.vector."""
        p, B = self.p, self.basis
        s = B.states.astype(int)
        o = np.array(orbitals(p.l_max))
        n, (l, m), kind = s//p.modes_per_radius, o[(s//4) % len(o)].transpose(2, 0, 1), s % 4
        index = np.full((p.l_max + 1,)*3, -1)
        index[tuple(triples.T)] = np.arange(len(triples))
        out = np.zeros(B.dim)
        for q in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            sign = round(np.linalg.det(np.eye(3)[list(q)]))
            a, b, c = q     # positions of the proton, the neutron of the pair, and the other neutron
            use = (kind[:, a] == PROTON) & (kind[:, b] == NEUTRON) & (kind[:, c] == self.third) & (n[:, a] == n[:, b])
            for i in np.flatnonzero(use):
                t = index[l[i, a], l[i, b], l[i, c]]
                if t >= 0:
                    x = w3j(*(int(z) for z in (*l[i, [a, b, c]], *m[i, [a, b, c]])))
                    out[i] += sign*x*v[n[i, a], n[i, b], n[i, c], t, 0]
        return out

    def step(self, dt):
        """The compiled symmetric step in the grouped form."""
        return self.basis.compile(symmetric_order([[t] for t in self.terms], two_body_groups(self.two_body), dt))


def exact_correlators(coefficients, times, symmetric):
    """<left| exp(-i H t) |v> for each time from the Lanczos coefficients of nd_estimator.py. The result has the index (time, left)."""
    from scipy.linalg import eigh_tridiagonal
    norm, alpha, beta, overlap = coefficients
    e, u = eigh_tridiagonal(alpha, beta[:len(alpha) - 1])
    weights = norm*u[0]*(overlap.T @ u)
    return (3 if symmetric else 1)*np.exp(-1j*np.outer(times, e)) @ weights.T
