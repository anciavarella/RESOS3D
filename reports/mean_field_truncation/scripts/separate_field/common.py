"""Helpers for the experiments on the closure of separately evolved operators (scratch, not part of the repository)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from rlm3d.cubic import CubicParams, hamiltonian_terms, lattice_params, point_nucleons, product_source
from rlm3d.separate_field import Sectors, cluster


def params(a, L=2, fv=1.0, fk=1.0):
    """Lattice with the couplings multiplied by fv and the hopping multiplied by fk."""
    p = lattice_params(a, L)
    return CubicParams(p.a, p.L, p.c_s*fv, p.c_t*fv, 0.0, p.m_n/fk)


def full_derivative(S, x, top):
    """i [H, X] for g = 1 with all ranks up to top, as in the first part of separate_field.derivative."""
    g = 1
    total = {k: 0 for k in range(g, top + 1)}
    for r, v in x.items():
        for k, m in S.lifts(g, v, r, top).items():
            total[k] = total[k] + m
    d = {k: S.commutator(g, m, k) for k, m in total.items()}
    for r in range(g, top + 1):
        for k, m in S.lifts(g, d[r], r, top).items():
            if k > r:
                d[k] = d[k] - m
    return d


def pair_amplitudes(S, psi, n):
    """P[l, l'] = c_l' c_l psi for the bra with the amplitudes psi of n nucleons, as an array (modes, modes, dim of n - 2)."""
    N = S.n_modes
    out = np.zeros((N, N, S.dim[n - 2]), complex)
    for l in range(N):
        a = S.c[n][l] @ psi
        for m in range(N):
            if m != l:
                out[l, m] = S.c[n - 1][m] @ a
    return out


def gamma2(S, psi, n):
    """<c^dag_l c^dag_l' c_q' c_q> as an array [l, l', q, q'] for the bra psi."""
    P = pair_amplitudes(S, psi, n)
    return np.einsum("abs,cds->abcd", P, P.conj())/np.vdot(psi, psi).real


def gamma2_det(rho):
    return np.einsum("ac,bd->abcd", rho, rho) - np.einsum("ad,bc->abcd", rho, rho)


class Double:
    """The double contraction of a tensor of rank 3 (g = 1) with a two-body array G[l, l', q, q']: (1/4) sum G c_l' c_l x c_q^T c_q'^T, a tensor of rank 1."""

    def __init__(self, S):
        self.S = S
        N = S.n_modes
        pairs = S.sets[2]
        self.l, self.lp = np.array(pairs).T
        self.E = sp.vstack([sp.csr_matrix(S.c[1][m] @ S.c[2][l]) for l, m in pairs]).tocsr()          # (pairs, pairs)
        self.R = sp.vstack([S.c[2][m] @ S.c[3][q] for q, m in pairs]).tocsr()                           # rows (pair, m), columns triples

    def __call__(self, x, G):
        N = self.S.n_modes
        Gp = G[self.l[:, None], self.lp[:, None], self.l[None, :], self.lp[None, :]]                     # [K, P]
        W = np.asarray((self.R @ np.asarray(self.E @ x).T).T).reshape(len(self.l), len(self.l), N)        # [K, P, m]
        return np.einsum("kp,kpm->m", Gp, W).reshape(1, N)


def closure(S, D, d, rank, rho, lam=None):
    """Replace the rank 3 part of d (g = 1, rank = 2) by its contractions. lam is the cumulant array or None."""
    z = d.pop(3)
    if rho is None:
        return d
    z2 = S.contract(1, z, 3, rho)
    z1 = S.contract(1, z2, 2, rho)
    if rank == 2:
        d[2] = d[2] + z2
        d[1] = d[1] - z1/2
    else:                                   # rank 1: C z - C^2 z/2 keeps only the part of rank 1
        d[1] = d[1] + z1/2
    if lam is not None:
        d[1] = d[1] + D(z, lam)
    return d


def rk4(y, rhs, dt):
    def add(y, h, d):
        return [{r: a[r] + h*b[r] for r in a} for a, b in zip(y, d)]
    k1 = rhs(y)
    k2 = rhs(add(y, dt/2, k1))
    k3 = rhs(add(y, dt/2, k2))
    k4 = rhs(add(y, dt, k3))
    for h, k in ((dt/6, k1), (dt/3, k2), (dt/3, k3), (dt/6, k4)):
        y = add(y, h, k)
    return y


def bras(S, y):
    out = [np.ones(1, complex)]
    for n, x in enumerate(y):
        out.append(S.multiply(1, out[-1], n, x))
    return out
