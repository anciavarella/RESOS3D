"""One pion exchange with the local regulator (Eqs. Vpi, wlambda, and Vope of the note).

The potential functions are in MeV and the radius is in fm. The function ope_matrix gives the matrix
elements between modes, from which the fermion terms are built.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legval

from .angular import cg, harmonic_matrix, harmonic_matrix_conj
from .basis import HBARC

M_PI, F_PI, G_A = 138.0/HBARC, 92.2/HBARC, 1.27     # fm^-1, fm^-1, and no unit
V_PI = G_A**2*M_PI**2/(48*np.pi*F_PI**2)*HBARC      # v_pi in MeV fm

_x, _w = leggauss(400)
_x, _w = 0.5*(_x + 1), 0.5*_w

SX, SY, SZ = (np.array(s, complex) for s in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]))
SPHERICAL = {1: -(SX + 1j*SY)/np.sqrt(2), 0: SZ, -1: (SX - 1j*SY)/np.sqrt(2)}
S1S2 = sum(np.kron(s, s) for s in (SX, SY, SZ))


def sigma_rank2(q):
    """Component q of the product of the two spins coupled to rank 2."""
    return sum(cg(1, mu, 1, nu, 2, q)*np.kron(SPHERICAL[mu], SPHERICAL[nu])
               for mu in (-1, 0, 1) for nu in (-1, 0, 1))


def regulator(r, r_0):
    return -np.expm1(-(r/r_0)**4)


def w_y(r, r_0):
    """Y_pi f in fm^-1."""
    return np.exp(-M_PI*r)/r*regulator(r, r_0)


def w_t(r, r_0):
    """T_pi f in fm^-1."""
    x = M_PI*r
    return (1 + 3/x + 3/x**2)*np.exp(-x)/r*regulator(r, r_0)


def legendre_coefficients(F, r1, r2, lam_max):
    """Coefficients of the expansion of F(r12) in P_lam(z), with the substitution z = 1 - 2 x^2."""
    z = 1 - 2*_x**2
    Fz = F(np.sqrt((r1 - r2)**2 + 4*r1*r2*_x**2))*4*_x*_w
    return np.array([(2*k + 1)/2*np.sum(Fz*legval(z, [0]*k + [1])) for k in range(lam_max + 1)])


@lru_cache(maxsize=None)
def _harmonics(l_max):
    big = l_max + 2         # the sum over intermediate states in Eq. (GG) is not truncated at l_max
    keys = [(k, q) for k in range(max(2*l_max + 2, 2) + 1) for q in range(-k, k + 1)]
    return ({k: harmonic_matrix(*k, big) for k in keys},
            {k: harmonic_matrix_conj(*k, big) for k in keys})


def spatial(l_max, r1, r2, r_0):
    """Central operator and the five components of the tensor operator."""
    nt = (l_max + 1)**2

    def two(A, B):
        return np.einsum('ac,bd->abcd', A[:nt, :nt], B[:nt, :nt])

    Y, Y_conj = _harmonics(l_max)
    vk = legendre_coefficients(lambda r: w_y(r, r_0), r1, r2, 2*l_max)
    central = sum(vk[k]*4*np.pi/(2*k + 1)*two(Y_conj[k, mu], Y[k, mu])
                  for k in range(2*l_max + 1) for mu in range(-k, k + 1))
    tk = legendre_coefficients(lambda r: w_t(r, r_0)/r**2, r1, r2, 2*l_max + 2)
    tensor = {}
    for q in range(-2, 3):
        S = 0
        for k in range(2*l_max + 3):
            c = tk[k]*4*np.pi/(2*k + 1)
            for kap in range(-k, k + 1):
                A, B = Y_conj[k, kap], Y[k, kap]
                S = S + c*r1**2*two(A @ Y[2, q], B) + c*r2**2*two(A, B @ Y[2, q])
                for mu in (-1, 0, 1):
                    if abs(q - mu) <= 1:
                        S = S - (c*np.sqrt(40*np.pi/3)*r1*r2*cg(1, mu, 1, q - mu, 2, q)
                                 * two(A @ Y[1, mu], B @ Y[1, q - mu]))
        tensor[q] = S
    return central, tensor


def ope_matrix(l_max, r1, r2, r_0):
    """V^{n n'} of one pion exchange (Eq. Vope) in MeV."""
    from .hamiltonian import assemble     # hamiltonian.py imports this module
    central, tensor = spatial(l_max, r1, r2, r_0)
    tt = S1S2.reshape(2, 2, 2, 2)
    V = assemble(V_PI*central, tt, tt)
    for q in range(-2, 3):
        V = V + assemble(V_PI*np.sqrt(24*np.pi/5)*(-1)**q*tensor[q],
                         sigma_rank2(-q).reshape(2, 2, 2, 2), tt)
    if np.abs(V.imag).max() > 1e-10*np.abs(V).max():
        raise ValueError("the matrix elements are not real")
    return V.real
