"""Cluster amplitudes of an exact state of two deuterons, and the states that are given by amplitudes (TDHF_TDCC_PLAN.md).

The occupied orbitals are the right functions R[i, x] and the left functions L[i, x] with sum_x L[i, x] R[j, x] = delta_ij for equal components. The nucleons i = 0, 1 are protons and i = 2, 3 are neutrons. T_1 is contained in R, since
exp(T_1) prod_i c^dag_i |0> is the product of the orbitals R[i] = phi_i + t_i. The amplitudes of T_2 are T[i, x, j, y] for the nucleons i and j at x and y, with T[i, x, j, y] = T[j, y, i, x], and for equal components with T[i, x, j, y] = -T[i, y, j, x],

    T_2 = (1/2) sum_{i != j} w_ij sum_xy T[i, x, j, y] c^dag_x c^dag_y c_j c_i,

where w_ij is 1 for different and 1/2 for equal components. The amplitudes of the left state <Phi| (1 + Lambda_1 + Lambda_2) exp(-T_1 - T_2) are defined in the same way with the annihilation operators. For a given L the functions R and T are
ratios of contractions of the state, and Lambda_1 and Lambda_2 are densities of one and two nucleons of the state. This is exact for the complete operators T and Lambda, and only the parts with one and two excitations are returned.
"""
import numba as nb
import numpy as np

from .collision_box import _add_products

PAIRS = ((0, 1), (2, 3))


def determinant(u):
    """The antisymmetric function of two nucleons in the orbitals u[0] and u[1]."""
    return np.outer(u[0], u[1]) - np.outer(u[1], u[0])


def best_pair(M):
    """Two orthonormal orbitals whose determinant has the largest overlap with the antisymmetric matrix M."""
    u = np.linalg.svd(M)[0][:, 0]
    v = u.conj() @ M
    return np.array([u, v/np.linalg.norm(v)])


def largest_determinant(S, psi, starts=6, previous=None, seed=1, tol=1e-9, steps=500):
    """Orbitals phi[i, x] of the determinant with the largest weight and the weights that were found from all starting points, with the result from previous first.

    The maximization alternates between the protons and the neutrons, so that the weight is a lower bound of the maximum."""
    rng, N, found = np.random.default_rng(seed), S.box.N, []
    first = [] if previous is None else [S.pairs(determinant(previous[2:]))]
    for v in first + [None]*starts:
        if v is None:
            v = S.pairs(determinant(np.linalg.qr(rng.normal(size=(N, 2)) + 1j*rng.normal(size=(N, 2)))[0].T))
        old = 0
        for _ in range(steps):
            p = best_pair(S.matrix(psi @ v.conj().astype(psi.dtype)))
            n = best_pair(S.matrix(S.pairs(determinant(p)).conj().astype(psi.dtype) @ psi))
            v = S.pairs(determinant(n))
            w = abs(S.pairs(determinant(p)).conj() @ (psi @ v.conj().astype(psi.dtype)))**2
            if abs(w - old) < tol:
                break
            old = w
        found.append((w, np.concatenate([p, n])))
    return max(found, key=lambda f: f[0])[1], np.array([f[0] for f in found])


def natural_orbitals(gamma):
    """The two natural orbitals of each component with the largest occupation, and all occupations."""
    w, v = zip(*(np.linalg.eigh(g) for g in gamma))
    return np.concatenate([x[:, :-3:-1].T for x in v]), np.array(w)[:, ::-1]


def amplitudes(S, psi, L, left=True):
    """Dictionary with c0, R, T, and with left also l1 and l2, for the normalized state psi and the left orbitals L."""
    N, out = S.box.N, {}
    right = psi @ S.pairs(determinant(L[2:])).astype(psi.dtype)                         # the neutrons are removed
    lower = S.pairs(determinant(L[:2])).astype(psi.dtype) @ psi                         # the protons are removed
    c0 = S.pairs(determinant(L[:2])) @ right
    R, other, sign = np.empty((4, N), complex), (1, 0, 3, 2), (1, -1, 1, -1)
    for i in range(4):
        R[i] = sign[i]*(S.matrix(right) if i < 2 else S.matrix(lower)) @ L[other[i]]/c0
    T = np.zeros((4, N, 4, N), complex)
    for (i, j), v in zip(PAIRS, (right, lower)):
        t = S.matrix(v)/c0 - determinant(R[[i, j]])
        T[i, :, j], T[j, :, i] = t, t.T
    removed = {}
    for i in (0, 1):
        for k in (2, 3):
            s = sign[i]*sign[k]
            G = s*S.contract(psi, np.outer(L[other[i]], L[other[k]]))
            t = G/c0 - np.outer(R[i], R[k])
            T[i, :, k], T[k, :, i] = t, t.T
    for i in (0, 1):
        for k in (2, 3):                                        # the state without the nucleons i and k
            removed[i, k] = S.contract(psi, np.outer(L[i], L[k]))
    out.update(c0=c0, R=R, T=T, L=L)
    if left:
        gamma = S.density(psi)
        l1 = np.array([L[i] @ gamma[i//2] for i in range(4)])
        out["l1"] = project(l1, R, L)
        l2 = np.zeros((4, N, 4, N), complex)
        for (i, j), v in zip(PAIRS, ((psi.conj() @ lower), (right @ psi.conj()))):
            l2[i, :, j], l2[j, :, i] = S.matrix(v), S.matrix(v).T
        bra = psi.conj()
        for (i, k), g in removed.items():
            v = S.contract(bra, g)
            l2[i, :, k], l2[k, :, i] = v, v.T
        out["l2"] = project2(l2, R, L)
    return out


def project(l, R, L):
    """Remove the occupied part of the left functions l[i, x]."""
    same = np.arange(4)[:, None]//2 == np.arange(4)//2
    return l - np.einsum("ix,jx,ij,jy->iy", l, R, same, L)


def project2(l, R, L):
    same = (np.arange(4)[:, None]//2 == np.arange(4)//2).astype(float)
    l = l - np.einsum("ixky,jx,ij,jz->izky", l, R, same, L, optimize=True)
    return l - np.einsum("ixky,jy,kj,jz->ixkz", l, R, same, L, optimize=True)


@nb.njit(parallel=True, cache=True)
def _add_outer(psi, v, w):
    for p in nb.prange(len(v)):
        for q in range(len(w)):
            psi[p, q] += v[p]*w[q]


def right_state(S, R, T, dtype=complex):
    """exp(T_1 + T_2) |Phi> with all terms up to four excitations, without the normalization."""
    psi = S.zeros(dtype)
    add = lambda A, B, c: _add_products(psi, S.i, S.j, A.astype(dtype), B.astype(dtype), c)
    G = {(i, k): np.outer(R[i], R[k]) + T[i, :, k] for i in (0, 1) for k in (2, 3)}
    add(G[0, 2], G[1, 3], 1.0)
    add(G[0, 3], G[1, 2], -1.0)
    p, n = S.pairs(determinant(R[:2])), S.pairs(determinant(R[2:]))
    _add_outer(psi, (-2*p).astype(dtype), n.astype(dtype))
    _add_outer(psi, (p + S.pairs(T[0, :, 1])).astype(dtype), (n + S.pairs(T[2, :, 3])).astype(dtype))
    return psi


def left_state(S, L, l1, l2, T, dtype=complex):
    """The complex conjugate of the amplitudes of <Phi| (1 + Lambda_1 + Lambda_2) exp(-T_1 - T_2), so that vdot(left, right) is one."""
    psi = S.zeros(dtype)
    add = lambda A, B, c: _add_products(psi, S.i, S.j, A.astype(dtype), B.astype(dtype), c)
    b = 1 - sum(0.5*np.sum(l2[i, :, j]*T[i, :, j]) for i, j in PAIRS) - sum(np.sum(l2[i, :, k]*T[i, :, k]) for i in (0, 1) for k in (2, 3))
    other = (1, 0, 3, 2)
    for i in (0, 1):
        for k in (2, 3):
            add(l2[i, :, k], np.outer(L[other[i]], L[other[k]]), (-1.0)**(i + k))
    p, n = S.pairs(determinant(L[:2])), S.pairs(determinant(L[2:]))
    one = [S.pairs(determinant(np.array([l1[a], L[a + 1]])) + determinant(np.array([L[a], l1[a + 1]]))) for a in (0, 2)]
    _add_outer(psi, (b*p + one[0] + S.pairs(l2[0, :, 1])).astype(dtype), n.astype(dtype))
    _add_outer(psi, p.astype(dtype), (one[1] + S.pairs(l2[2, :, 3])).astype(dtype))
    return psi.conj()


def removed_norms(S, psi, amps, ket=None):
    """Norms of the states T_1 |Phi>, T_2 |Phi>, T_3 |Phi>, and T_4 |Phi> for orthonormal orbitals of the largest determinant, where T_1 = 0.

    The coefficients of three excitations are those of T_3, since T_1 T_2 = 0. T_4 |Phi> is the remaining part with four excitations.
    ket is the result of right_state, which is replaced by T_3 |Phi> + T_4 |Phi>."""
    c0, phi = amps["c0"], amps["L"].conj()
    N = S.box.N
    n = [0, np.linalg.norm(amps["R"] - phi)]
    T = amps["T"]
    n.append(np.sqrt(sum((0.5 if (i, j) in PAIRS else 1.0)*np.sum(np.abs(T[i, :, j])**2) for i in range(4) for j in range(i + 1, 4))))
    rest = right_state(S, amps["R"], T, psi.dtype) if ket is None else ket
    for r, v in zip(rest, psi):
        r[:] = v/c0 - r
    total = S.norm(rest)
    three = 0.0
    for first in (True, False):                                 # one neutron or one proton in an occupied orbital and the other three excited
        for k in (0, 1):
            f = phi[(2 if first else 0) + k].conj()
            A = np.zeros((S.n, N), complex)
            for y in range(N):                                 # contraction with one nucleon of the component
                column = S.index[y], S.sign[y]
                block = rest[:, column[0]] if first else rest[column[0]].T
                A[:, y] = (block*column[1]) @ f.astype(rest.dtype)
            three += np.sum(np.abs(A)**2)
    return np.array([n[1], n[2], np.sqrt(three), np.sqrt(max(total - three, 0.0))]), rest
