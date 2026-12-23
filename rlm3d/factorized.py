"""Correlators of two deuterons from separate evolutions of the annihilation operators.

The operator c_a(t) = U^dag c_a U is a sum of normal ordered terms with r annihilation operators and r - 1
creation operators, where r = 1, 2, ... is called the rank. The interaction conserves the particle number and gives zero on the vacuum.
Therefore, terms of rank r only produce terms of the same or a larger rank, and the coefficients up to a cutoff r_max are exact.
In <0| c_1(t) c_2(t) c_3(t) c_4(t) the k-th operator acts on a state of k nucleons, and the product is
exact for r_max = 4. A smaller r_max removes the terms in which more than r_max nucleons are connected in one operator.

The two deuterons have the total spin 2, so that all nucleons have spin up. The nucleons are p1, n1, p2, n2 (axes 0, 1, 2, 3), and
the contact interaction acts only between a proton and a neutron, with C = C_3S1(r_n). No three-body interaction contributes. The amplitudes are stored
as an array with one orbital index (n, l, m) for each nucleon and are not antisymmetrized. The antisymmetry is contained in the sink.

If the nucleon k is added to the nucleons S, the product X_S = U_S^dag U_(S+k) acts on the state in place of c_k(t).
The operator with the cutoff r_max is the sum of the connected parts of X_S with at most r_max - 1 nucleons in S
(function subset_weights). In the same way the pair operators d(t) = (c c)(t) are evolved separately (factorized with blocks="pair").
"""
from itertools import combinations
from math import comb

import numpy as np
from scipy.special import jv, sph_harm_y

from .angular import contact_angular, harmonic_matrix, harmonic_matrix_conj, orbitals
from .basis import HBARC

PROTONS = (0, 2)
DENSE_MAX = 5000     # largest dimension of a subset of nucleons for which the Hamiltonian is diagonalized


def subset_weights(n_spectators, n_max):
    """Coefficient of X_S for |S| = 0, ..., n_max in the sum of the connected parts with at most n_max spectators."""
    return [sum((-1)**(i - j)*comb(n_spectators - j, i - j) for i in range(j, n_max + 1)) for j in range(n_max + 1)]


class FourNucleons:
    """Two protons and two neutrons with spin up in the basis (n, l, m) for each nucleon.

    c is the coupling C_3S1(r_n) in MeV fm^3. The penalty with p.omega contains p.n_nucleons, which has to be 4.
    """

    def __init__(self, p, c):
        if p.n_nucleons != 4:
            raise ValueError("the penalty requires n_nucleons = 4")
        self.p, self.d = p, (p.l_max + 1)**2
        self.dim = p.n_r*self.d
        r = p.a*np.arange(1, p.n_r + 1)
        kin = HBARC**2/(2*p.m_n)
        l = np.array([l for l, _ in orbitals(p.l_max)])
        trap = p.m_n*p.omega**2/(2*p.n_nucleons*HBARC**2)
        hop = (2*np.eye(p.n_r) - np.eye(p.n_r, k=1) - np.eye(p.n_r, k=-1))*kin/p.a**2
        self.h = np.kron(hop, np.eye(self.d)) + np.diag((kin*l*(l + 1)/r[:, None]**2 + trap*r[:, None]**2).ravel())
        c = np.broadcast_to(c, p.n_r)
        w, v = np.linalg.eigh(contact_angular(p.l_max).reshape(self.d**2, -1))
        keep = w > 1e-12*w.max()
        self.pair = v[:, keep]                                          # states of two nucleons at one radius
        self.v = (c/(p.a*r**2))[:, None]*w[keep]                        # their energies, index (radius, state)
        self.spectra = {}
        self.dipoles = []
        if p.omega != 0:
            R = np.diag(r)
            self.dipoles = [(8*np.pi/3*trap*np.kron(R, harmonic_matrix_conj(1, m, p.l_max)), np.kron(R, harmonic_matrix(1, m, p.l_max)))
                            for m in (-1, 0, 1)]
        e = np.linalg.eigvalsh(self.h)
        self.one_range = np.array([e[0], e[-1]])
        self.pair_range = np.array([min(self.v.min(), 0), max(self.v.max(), 0)])
        norm = sum(np.linalg.norm(A, 2)*np.linalg.norm(B, 2) for A, B in self.dipoles)
        self.dipole_range = np.array([-norm, norm])

    @staticmethod
    def _along(A, x, axis):
        """The matrix A applied to one axis of x."""
        return np.moveaxis(np.tensordot(A, x, (1, axis)), 0, axis)

    @staticmethod
    def interacting(pair):
        return (pair[0] in PROTONS) != (pair[1] in PROTONS)

    def apply(self, x, nucleons, contacts=None):
        """The Hamiltonian of the given nucleons applied to x. The argument contacts restricts the interacting pairs."""
        out = np.zeros_like(x)
        for i in nucleons:
            out += self._along(self.h, x, i)
        n_r, d = self.p.n_r, self.d
        for i, j in combinations(nucleons, 2):
            if self.interacting((i, j)) and (contacts is None or (i, j) in contacts):
                y = np.moveaxis(x, (i, j), (0, 1))
                shape = y.shape[2:]
                n = np.arange(n_r)
                y = y.reshape(n_r, d, n_r, d, -1)[n, :, n].reshape(n_r, d*d, -1)
                y = np.matmul(self.pair, self.v[:, :, None]*np.matmul(self.pair.T, y))
                z = np.moveaxis(out, (i, j), (0, 1))                    # a view of out
                for k in range(n_r):
                    z[k*d:(k + 1)*d, k*d:(k + 1)*d] += y[k].reshape(d, d, *shape)
            for A, B in self.dipoles:
                out += self._along(A, self._along(B, x, j), i)
        return out

    def spectrum(self, nucleons):
        """Eigenvalues and eigenvectors of the given nucleons. The result is stored for each set of species."""
        key = tuple(i in PROTONS for i in nucleons)
        if key not in self.spectra:
            size = self.dim**len(nucleons)
            one = np.eye(size).reshape(*(self.dim if i in nucleons else 1 for i in range(4)), size)
            self.spectra[key] = np.linalg.eigh(self.apply(one, nucleons).reshape(size, size))
        return self.spectra[key]

    def evolve(self, x, nucleons, t, contacts=None, tol=1e-13):
        """exp(-i H t) of the given nucleons on x. The matrix of H is real and symmetric.

        Small subsets of the nucleons are diagonalized, and the Chebyshev expansion is used for the others.
        """
        if not nucleons or t == 0:
            return x
        k = len(nucleons)
        if contacts is None and self.dim**k <= DENSE_MAX:
            e, u = self.spectrum(nucleons)
            y = np.moveaxis(x, nucleons, range(k))

            def real_product(A, z):         # A is real, so the real and imaginary parts are separate columns
                return (A @ np.ascontiguousarray(z).view(float)).view(complex)
            z = real_product(u, np.exp(-1j*e*t)[:, None]*real_product(u.T, y.reshape(len(e), -1).astype(complex)))
            return np.moveaxis(z.reshape(y.shape), range(k), nucleons)
        pairs = list(combinations(nucleons, 2))
        n_int = sum(self.interacting(q) and (contacts is None or q in contacts) for q in pairs)
        lo, hi = len(nucleons)*self.one_range + n_int*self.pair_range + len(pairs)*self.dipole_range
        mid, half = (lo + hi)/2, 1.001*(hi - lo)/2
        z = half*abs(t)
        n = int(z + 12*z**(1/3) + 30)
        b = 2*(-1j*np.sign(t))**np.arange(n)*jv(np.arange(n), z)
        b[0] /= 2
        n = np.flatnonzero(np.abs(b) > tol)[-1] + 1

        def h(y):
            return (self.apply(y, nucleons, contacts) - mid*y)/half
        old, new = x, h(x)
        out = b[0]*old + b[1]*new
        for k in range(2, n):
            old, new = new, 2*h(new) - old
            out += b[k]*new
        return np.exp(-1j*mid*t)*out

    def factorized(self, source, t, n_max, blocks="nucleon"):
        """The state <0| O(t) from separately evolved operators with the cutoff n_max on the number of spectators.

        With blocks="nucleon" the operators c(t) have the rank r_max = n_max + 1 (exact for n_max = 3). With
        blocks="pair" the operators d(t) of the two pairs have n_max + 2 annihilation operators (exact for n_max = 2).
        """
        x = source.astype(complex)
        for block in {"nucleon": [(0,), (1,), (2,), (3,)], "pair": [(0, 1), (2, 3)]}[blocks]:
            before = tuple(range(block[0]))
            weights = subset_weights(len(before), min(n_max, len(before)))
            total = 0
            for size, weight in enumerate(weights):
                for S in combinations(before, size) if weight else ():
                    total = total + weight*self.evolve(self.evolve(x, S, -t), S + block, t)
            x = total
        return x

    def source(self, k=0.0, b=4.0, n_theta=None):
        """The operator C d C d of two pairs, each at one point x and y, with the wavefunction phi_0s(R) j_0(k |x - y|).

        R = (x + y)/2 and b is the width of the center of mass in fm. The angular integrals use a product quadrature. The norm is one.
        """
        p, d = self.p, self.d
        n_theta = n_theta or 4*p.l_max + 6
        ct, wt = np.polynomial.legendre.leggauss(n_theta)
        phi = 2*np.pi*np.arange(2*n_theta)/(2*n_theta)
        st = np.sqrt(1 - ct**2)
        omega = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.outer(ct, np.ones_like(phi))], -1).reshape(-1, 3)
        weight = np.repeat(wt*np.pi/n_theta, 2*n_theta)
        theta, ph = np.arccos(omega[:, 2]), np.arctan2(omega[:, 1], omega[:, 0])
        Y = np.array([sph_harm_y(l, m, theta, ph) for l, m in orbitals(p.l_max)]).conj()
        G = np.einsum('q,aq,bq->abq', weight, Y, Y).reshape(d*d, -1)
        r = p.a*np.arange(1, p.n_r + 1)
        c = self.v[:, -1]*r**2                                          # proportional to C(r_n)
        cos = omega @ omega.T
        x = np.zeros((p.n_r, d, p.n_r, d, p.n_r, d, p.n_r, d))
        for i in range(p.n_r):
            for j in range(p.n_r):
                R2 = (r[i]**2 + r[j]**2 + 2*r[i]*r[j]*cos)/4
                rho = np.sqrt(np.maximum(r[i]**2 + r[j]**2 - 2*r[i]*r[j]*cos, 0))
                F = c[i]*c[j]*np.exp(-R2/(2*b**2))*np.sinc(k*rho/np.pi)
                x[i, :, i, :, j, :, j, :] = (G @ F @ G.T).real.reshape((d,)*4)
        x = x.reshape((self.dim,)*4)
        return x/np.linalg.norm(x)

    @staticmethod
    def antisymmetrize(x):
        """Projection onto the states that are antisymmetric in the two protons and in the two neutrons."""
        x = (x - x.transpose(2, 1, 0, 3))/2
        return (x - x.transpose(0, 3, 2, 1))/2


def evolve_annihilator(factors, a, n_modes, n_steps, r_max=None):
    """c_a(t) after n_steps of the Trotter step in the basis {1, c, c^dag, c^dag c}, as the dictionary of prop_opbasis.py.

    factors is the result of compile_step of that module. Products with more than r_max operators c are removed after every
    factor, which does not change the coefficients of the other products.
    """
    from .prop_opbasis import apply_term
    op, low = {1 << a: 1.0 + 0j}, (1 << n_modes) - 1
    for _ in range(n_steps):
        for factor in factors:
            for action in factor:
                apply_term(op, action, n_modes)
            if r_max is not None:
                for k in [k for k in op if (k & low).bit_count() > r_max]:
                    del op[k]
    return op


def coefficient_counts(n_r, l_max):
    """Numbers of coefficients for two protons and two neutrons with spin up, with the conservation of M_L only.

    Returns (states of four nucleons with M_L = 0, {r: coefficients of rank r of the operators c_a(t) for all a of one species}).
    """
    m = np.array([m for _, m in orbitals(l_max)])
    one = (n_r*np.bincount(m + l_max)).astype(object)                                # number of modes for each m, centered
    twice = np.zeros(4*l_max + 1, object)
    twice[::2] = one
    two = (np.convolve(one, one) - twice)//2                        # two identical nucleons
    pn = np.convolve(one, one)

    def matches(*parts):
        """Number of combinations with the sum of all m equal to zero. The distributions are symmetric in m."""
        x = np.array([1], object)
        for q in parts:
            x = np.convolve(x, q)
        return int(x[len(x)//2])
    # c_p(t): c_p, then n^dag (p n), then p^dag n^dag (p p n) and n^dag n^dag (p n n), then p^dag n^dag n^dag (p p n n)
    ranks = {1: matches(one, one), 2: matches(one, one, pn),
             3: matches(one, pn, two, one) + matches(one, two, one, two), 4: matches(one, one, two, two, two)}
    return matches(two, two), ranks
