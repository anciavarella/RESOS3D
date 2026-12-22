"""Exact matrices used as references by the tests."""
import math

import numpy as np
import scipy.sparse as sp

from rlm3d.angular import orbitals

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0 + 0j, -1.0])


def sphere(n_theta):
    """Product quadrature on the sphere, exact for polynomials of degree below 2 n_theta."""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    n_phi = 2*n_theta
    phi = 2*np.pi*np.arange(n_phi)/n_phi
    TH, PH = np.meshgrid(np.arccos(x), phi, indexing='ij')
    W = np.outer(w, np.full(n_phi, 2*np.pi/n_phi))
    return TH.ravel(), PH.ravel(), W.ravel()


class Fock:
    """Sparse matrices on the full Fock space of n modes in the Jordan-Wigner representation.

    The vacuum is the first basis state.
    """

    def __init__(self, n):
        self.n = n
        self.one = sp.identity(2**n, dtype=complex, format='csr')
        self.gamma = []
        for j in range(n):
            for P in (SX, SY):
                left = sp.identity(1)
                for _ in range(j):
                    left = sp.kron(left, sp.csr_matrix(SZ))
                self.gamma.append(sp.csr_matrix(
                    sp.kron(sp.kron(left, sp.csr_matrix(P)), sp.identity(2**(n - 1 - j)))))
        self.c = [(self.gamma[2*j] + 1j*self.gamma[2*j + 1])/2 for j in range(n)]
        self.cd = [x.conj().T.tocsr() for x in self.c]
        self.number = sum(self.cd[j] @ self.c[j] for j in range(n))
        self.vac = np.zeros(2**n, complex)
        self.vac[0] = 1

    def monomial(self, A):
        """Gamma_A from its definition."""
        m = self.one
        for x in A:
            m = m @ self.gamma[x]
        return 1j**(len(A)*(len(A) - 1)//2 % 4)*m

    def term(self, t):
        """Matrix of a Hermitian fermion term from its definition."""
        m = self.one
        for j in t.cre:
            m = m @ self.cd[j]
        for j in t.ann[::-1]:
            m = m @ self.c[j]
        if not t.diagonal:
            m = m + m.conj().T
        return t.coef*m

    def total(self, matrices):
        return sum(matrices, sp.csr_matrix(self.one.shape, dtype=complex))


def max_abs(M):
    """Largest magnitude of the elements of a sparse or dense matrix."""
    return float(abs(M).max()) if min(M.shape) else 0.0


def angular_momentum_z_x(l_max):
    """J_z and J_x of one nucleon at one radius, in the order of the modes."""
    o = orbitals(l_max)
    n = len(o)
    Lz = np.diag([m for (_, m) in o]).astype(complex)
    Lp = np.zeros((n, n), complex)
    for i, (l, m) in enumerate(o):
        if m < l:
            Lp[o.index((l, m + 1)), i] = math.sqrt(l*(l + 1) - m*(m + 1))
    Lx = (Lp + Lp.conj().T)/2
    I2 = np.eye(2)
    return tuple(np.kron(np.kron(L, I2), I2) + np.kron(np.kron(np.eye(n), s/2), I2)
                 for L, s in ((Lz, SZ), (Lx, SX)))


def symmetry_errors(V, l_max):
    """Deviation from hermiticity and the commutators of a two-body matrix with J_z and J_x."""
    d = V.shape[0]
    M = V.reshape(d*d, d*d)
    out = [max_abs(M - M.conj().T)]
    for J in angular_momentum_z_x(l_max):
        J = sp.csr_matrix(J)
        I = sp.identity(d, format='csr')
        J2 = (sp.kron(J, I) + sp.kron(I, J)).tocsr()
        S = sp.csr_matrix(M)
        out.append(max_abs((S @ J2 - J2 @ S)))
    return out
