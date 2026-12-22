"""One pion exchange in the |r l m> basis, moved from writeup/check_matrix_elements.py.

One pion exchange is not part of the package in the first milestone. These functions are used only
to keep the checks of the formulas of the note as unit tests.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legval

from rlm3d.angular import cg, harmonic_matrix, harmonic_matrix_conj
from rlm3d.basis import HBARC
from rlm3d.hamiltonian import assemble
from .helpers import SX, SY, SZ

M_PI, F_PI, G_A, R_0 = 138.0/HBARC, 92.2/HBARC, 1.27, 1.0
V_0 = G_A**2*M_PI**2/(48*np.pi*F_PI**2)
_x, _w = leggauss(400)
_x, _w = 0.5*(_x + 1), 0.5*_w

SPHERICAL = {1: -(SX + 1j*SY)/np.sqrt(2), 0: SZ, -1: (SX - 1j*SY)/np.sqrt(2)}
S1S2 = sum(np.kron(s, s) for s in (SX, SY, SZ))


def sigma_rank2(q):
    return sum(cg(1, mu, 1, nu, 2, q)*np.kron(SPHERICAL[mu], SPHERICAL[nu])
               for mu in (-1, 0, 1) for nu in (-1, 0, 1))


def regulator(r):
    return -np.expm1(-(r/R_0)**4)


def w_y(r):
    return np.exp(-M_PI*r)/r*regulator(r)


def w_t(r):
    x = M_PI*r
    return (1 + 3/x + 3/x**2)*np.exp(-x)/r*regulator(r)


def legendre_coefficients(F, r1, r2, lam_max):
    z = 1 - 2*_x**2
    Fz = F(np.sqrt((r1 - r2)**2 + 4*r1*r2*_x**2))*4*_x*_w
    return np.array([(2*k + 1)/2*np.sum(Fz*legval(z, [0]*k + [1])) for k in range(lam_max + 1)])


def spatial(l_max, r1, r2):
    """Central operator and the five components of the tensor operator."""
    big = l_max + 2         # the sum over intermediate states in Eq. (GG) is not truncated at l_max
    nt = (l_max + 1)**2

    def two(A, B):
        return np.einsum('ac,bd->abcd', A[:nt, :nt], B[:nt, :nt])

    Y = {(k, q): harmonic_matrix(k, q, big) for k in range(2*l_max + 3) for q in range(-k, k + 1)}
    Y.update({(k, q): harmonic_matrix(k, q, big) for k in (1, 2) for q in range(-k, k + 1)})
    vk = legendre_coefficients(w_y, r1, r2, 2*l_max)
    central = sum(vk[k]*4*np.pi/(2*k + 1)*two(harmonic_matrix_conj(k, mu, big), Y[k, mu])
                  for k in range(2*l_max + 1) for mu in range(-k, k + 1))
    tk = legendre_coefficients(lambda r: w_t(r)/r**2, r1, r2, 2*l_max + 2)
    tensor = {}
    for q in range(-2, 3):
        S = 0
        for k in range(2*l_max + 3):
            c = tk[k]*4*np.pi/(2*k + 1)
            for kap in range(-k, k + 1):
                A, B = harmonic_matrix_conj(k, kap, big), Y[k, kap]
                S = S + c*r1**2*two(A @ Y[2, q], B) + c*r2**2*two(A, B @ Y[2, q])
                for mu in (-1, 0, 1):
                    if abs(q - mu) <= 1:
                        S = S - (c*np.sqrt(40*np.pi/3)*r1*r2*cg(1, mu, 1, q - mu, 2, q)
                                 * two(A @ Y[1, mu], B @ Y[1, q - mu]))
        tensor[q] = S
    return central, tensor


def ope_matrix(l_max, r1, r2):
    """V^{n n'} of one pion exchange (Eq. Vope) in fm^-1."""
    central, tensor = spatial(l_max, r1, r2)
    tt = S1S2.reshape(2, 2, 2, 2)
    V = assemble(V_0*central, tt, tt)
    for q in range(-2, 3):
        V = V + assemble(V_0*np.sqrt(24*np.pi/5)*(-1)**q*tensor[q],
                         sigma_rank2(-q).reshape(2, 2, 2, 2), tt)
    return V
