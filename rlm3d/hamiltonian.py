"""The Hamiltonian as a list of Hermitian fermion terms.

The kinetic term, the leading-order contact interaction, the center-of-mass penalty, and one pion
exchange (if Params.r_0 is given) are included. The list of terms returned by
hamiltonian_terms is the only source of the Hamiltonian, and the Majorana form is computed from it
in majorana.py.
"""
from typing import NamedTuple

import numpy as np

from .angular import contact_angular, legendre_pair
from .basis import HBARC
from .ope import ope_matrix

# Matrix elements below this fraction of the largest element of their block are rounding errors.
REL_TOL = 1e-12


class FermionTerm(NamedTuple):
    """One Hermitian term with a real coefficient.

    With cre = (i,) and ann = (j,) the term is coef (c^dag_i c_j + h.c.), and with cre = (a, b) and
    ann = (c, d) it is coef (c^dag_a c^dag_b c_d c_c + h.c.). The Hermitian conjugate is not added
    if cre is equal to ann, so these terms are coef n_i and coef n_a n_b. The indices satisfy a < b,
    c < d, and cre <= ann. Three-body terms have three increasing modes in cre and in ann, with the
    operators of ann in the opposite order.
    """
    coef: float
    cre: tuple
    ann: tuple

    @property
    def diagonal(self):
        return self.cre == self.ann


def spin_operators():
    """The operators 1 and sigma_1 . sigma_2 with the indices (s1, s2, s1', s2')."""
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1.0 + 0j, -1.0])
    ss = sum(np.kron(s, s) for s in (sx, sy, sz)).real
    return np.eye(4).reshape(2, 2, 2, 2), ss.reshape(2, 2, 2, 2)


def assemble(spatial, spin, isospin):
    """Two-body matrix element V[(o1 s1 t1), (o2 s2 t2), (o3 s3 t3), (o4 s4 t4)].

    Each argument has the indices (1, 2, 3, 4) of its own factor space.
    """
    n = spatial.shape[0]
    V = np.einsum('abcd,efgh,ijkl->aeibfjcgkdhl', spatial, spin, isospin)
    return V.reshape((4*n,)*4)


def penalty_matrix(p, n, np_):
    """V^{n n'} of the two-body term of the center-of-mass penalty (Eq. Vpen) in MeV."""
    one, _ = spin_operators()
    pref = p.m_n*p.omega**2/(p.n_nucleons*HBARC**2)*p.radius(n)*p.radius(np_)
    return assemble(pref*legendre_pair(1, p.l_max), one, one)


def contact_matrix(p, n):
    """V^{n n} of the contact interaction (Eq. Vcontact) with C_S(r_n) and C_T(r_n), in MeV."""
    one, ss = spin_operators()
    c_s, c_t = p.couplings(n)
    pref = 1/(p.a*p.radius(n)**2)
    return assemble(pref*contact_angular(p.l_max), c_s*one + c_t*ss, one)


def one_body_terms(p):
    """Kinetic term and one-body term of the penalty (Eq. Honebody).

    The diagonal terms come first, followed by the hopping terms on the links (n, n+1) with odd n
    and then with even n. Hopping terms on links of equal parity commute.
    """
    kin = HBARC**2/(p.m_n*p.a**2)
    d = p.modes_per_radius
    terms = []
    for n in range(1, p.n_r + 1):
        r = p.radius(n)
        for k in range(d):
            l = int(np.sqrt(k//4))
            e = (kin + l*(l + 1)*HBARC**2/(2*p.m_n*r**2)
                 + p.m_n*p.omega**2*r**2/(2*p.n_nucleons*HBARC**2))
            j = (n - 1)*d + k
            terms.append(FermionTerm(e, (j,), (j,)))
    for start in (1, 2):
        for n in range(start, p.n_r, 2):
            for k in range(d):
                j = (n - 1)*d + k
                terms.append(FermionTerm(-kin/2, (j,), (j + d,)))
    return terms


def _terms_from_pairs(W, cre_pairs, ann_pairs, tol):
    """Hermitian terms of sum W[P, Q] c^dag_a c^dag_b c_d c_c with P = (a, b) and Q = (c, d)."""
    if np.abs(W - W.T).max(initial=0.0) > tol:
        raise ValueError("the two-body matrix is not symmetric")
    rows, cols = np.nonzero(np.triu(np.abs(W) > tol))
    return [FermionTerm(float(W[i, j]), cre_pairs[i], ann_pairs[j])
            for i, j in zip(rows.tolist(), cols.tolist())]


def same_radius_terms(V, offset=0):
    """Terms of (1/2) sum V_{ab;cd} c^dag_a c^dag_b c_d c_c for two nucleons at one radius.

    The coefficient is antisymmetrized, so each term appears once with a < b and c < d.
    """
    d = V.shape[0]
    tol = REL_TOL*np.abs(V).max(initial=0.0)
    A = 0.5*(V - V.transpose(1, 0, 2, 3) - V.transpose(0, 1, 3, 2) + V.transpose(1, 0, 3, 2))
    ia, ib = np.triu_indices(d, 1)
    W = A[ia, ib][:, ia, ib]
    pairs = [(offset + a, offset + b) for a, b in zip(ia.tolist(), ib.tolist())]
    return _terms_from_pairs(W, pairs, pairs, tol)


def different_radii_terms(V, offset1, offset2):
    """Terms of sum V_{ab;cd} c^dag_a c^dag_b c_d c_c with a, c at one radius and b, d at another.

    The two orders of the radii in Eq. (Htwobody) are equal, which cancels the factor 1/2.
    """
    if offset1 >= offset2:
        raise ValueError("offset1 has to be smaller than offset2")
    d = V.shape[0]
    tol = REL_TOL*np.abs(V).max(initial=0.0)
    pairs = [(offset1 + a, offset2 + b) for a in range(d) for b in range(d)]
    return _terms_from_pairs(V.reshape(d*d, d*d), pairs, pairs, tol)


def two_body_terms(p):
    """Contact interaction, two-body term of the penalty, and one pion exchange as fermion terms.

    At equal radii the interactions are added before the terms are formed.
    """
    d = p.modes_per_radius
    unit = penalty_matrix(p, 1, 1)      # the penalty is proportional to r_n r_n'
    terms = []
    for n in range(1, p.n_r + 1):
        V = contact_matrix(p, n) + unit*n**2
        if p.r_0 is not None:
            V = V + ope_matrix(p.l_max, p.radius(n), p.radius(n), p.r_0)
        terms += same_radius_terms(V, (n - 1)*d)
    if p.omega != 0 or p.r_0 is not None:
        for n in range(1, p.n_r + 1):
            for np_ in range(n + 1, p.n_r + 1):
                V = unit*n*np_
                if p.r_0 is not None:
                    V = V + ope_matrix(p.l_max, p.radius(n), p.radius(np_), p.r_0)
                terms += different_radii_terms(V, (n - 1)*d, (np_ - 1)*d)
    return terms


def hamiltonian_terms(p):
    """All Hermitian fermion terms, with the one-body terms first."""
    return one_body_terms(p) + two_body_terms(p)
