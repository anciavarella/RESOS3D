"""Angular momentum coefficients of Section IV of writeup/hamiltonian_basis_note.tex.

All angular momenta in this module are integers. The functions cg, w3j, gaunt, and gpair were moved
from writeup/check_matrix_elements.py.
"""
import math
from functools import lru_cache

import numpy as np

_fact = math.factorial


@lru_cache(maxsize=None)
def cg(j1, m1, j2, m2, J, M):
    """Clebsch-Gordan coefficient <j1 m1 j2 m2 | J M> for integer angular momenta."""
    if (m1 + m2 != M or J < abs(j1 - j2) or J > j1 + j2
            or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J):
        return 0.0
    pre = math.sqrt((2*J + 1)*_fact(J + j1 - j2)*_fact(J - j1 + j2)*_fact(j1 + j2 - J)
                    / _fact(j1 + j2 + J + 1))
    pre *= math.sqrt(_fact(J + M)*_fact(J - M)*_fact(j1 - m1)*_fact(j1 + m1)
                     * _fact(j2 - m2)*_fact(j2 + m2))
    s = 0.0
    for k in range(j1 + j2 - J + 1):
        d = [k, j1 + j2 - J - k, j1 - m1 - k, j2 + m2 - k, J - j2 + m1 + k, J - j1 - m2 + k]
        if min(d) < 0:
            continue
        s += (-1)**k/math.prod(_fact(x) for x in d)
    return pre*s


def w3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol for integer angular momenta."""
    if m1 + m2 + m3 != 0:
        return 0.0
    return (-1)**(j1 - j2 - m3)/math.sqrt(2*j3 + 1)*cg(j1, m1, j2, m2, j3, -m3)


def gaunt(l, m, lam, mu, lp, mp):
    """G^{lam mu}_{(l m)(lp mp)}, the integral of Y*_{l m} Y_{lam mu} Y_{lp mp} (Eq. Gaunt)."""
    return ((-1)**m*math.sqrt((2*l + 1)*(2*lam + 1)*(2*lp + 1)/(4*math.pi))
            * w3j(l, lam, lp, 0, 0, 0)*w3j(l, lam, lp, -m, mu, mp))


def gpair(l, m, lp, mp, L, M):
    """Integral of Y*_{L M} Y_{l m} Y_{lp mp} in terms of Clebsch-Gordan coefficients (Eq. Gpair)."""
    return (math.sqrt((2*l + 1)*(2*lp + 1)/(4*math.pi*(2*L + 1)))
            * cg(l, 0, lp, 0, L, 0)*cg(l, m, lp, mp, L, M))


def orbitals(l_max):
    """List of the pairs (l, m) with l <= l_max, ordered by l and then by m."""
    return [(l, m) for l in range(l_max + 1) for m in range(-l, l + 1)]


def harmonic_matrix(lam, mu, l_max):
    """Matrix of Y_{lam mu} between the orbitals with l <= l_max."""
    o = orbitals(l_max)
    return np.array([[gaunt(l, m, lam, mu, lp, mp) for (lp, mp) in o] for (l, m) in o])


def harmonic_matrix_conj(lam, mu, l_max):
    """Matrix of Y*_{lam mu} between the orbitals with l <= l_max."""
    return (-1)**mu*harmonic_matrix(lam, -mu, l_max)


def legendre_pair(lam, l_max):
    """Pi^lam, the matrix element of P_lam(r1hat . r2hat) between product states (Eq. Pi).

    The array has the indices (o1, o2, o3, o4), where nucleon 1 goes from o3 to o1 and nucleon 2
    goes from o4 to o2.
    """
    return 4*np.pi/(2*lam + 1)*sum(
        np.einsum('ac,bd->abcd', harmonic_matrix_conj(lam, mu, l_max),
                  harmonic_matrix(lam, mu, l_max))
        for mu in range(-lam, lam + 1))


@lru_cache(maxsize=None)
def contact_angular(l_max):
    """D, the integral of Y*_1 Y*_2 Y_3 Y_4, as a sum over the pair angular momentum (Eq. Vcontact).

    All values L <= 2 l_max are included.
    """
    o = orbitals(l_max)
    D = np.zeros((len(o),)*4)
    for L in range(2*l_max + 1):
        for M in range(-L, L + 1):
            g = np.array([[gpair(l, m, lp, mp, L, M) for (lp, mp) in o] for (l, m) in o])
            D += np.einsum('ab,cd->abcd', g, g)
    D.setflags(write=False)     # the array is cached
    return D
