"""Symmetries of the two-body matrices and the Hamiltonian of two nucleons."""
import numpy as np
import pytest

from rlm3d.angular import orbitals
from rlm3d.basis import HBARC, Params, mode_from_index
from rlm3d.hamiltonian import (contact_matrix, hamiltonian_terms, one_body_terms, penalty_matrix)
from .helpers import angular_momentum_z_x, symmetry_errors


def params(l_max, n_r, omega=4.0):
    return Params(a=0.5, n_r=n_r, l_max=l_max, omega=omega, c_s=-250.0, c_t=80.0)


@pytest.mark.parametrize("l_max", [0, 1, 2])
def test_two_body_matrices_are_symmetric(l_max):
    p = params(l_max, 3)
    for V in (contact_matrix(p, 2), penalty_matrix(p, 2, 2), penalty_matrix(p, 2, 3)):
        assert max(symmetry_errors(V, l_max)) < 1e-12*max(1.0, np.abs(V).max())


def test_angular_momentum_matches_mode_numbering():
    for l_max in (0, 1, 2):
        Jz, _ = angular_momentum_z_x(l_max)
        modes = [mode_from_index(j, l_max) for j in range(4*(l_max + 1)**2)]
        assert np.allclose(Jz, np.diag([m.m + m.two_sz/2 for m in modes]))


def test_contact_channels():
    """At l_max = 0 the contact interaction has the couplings C_S - 3 C_T and C_S + C_T."""
    p = params(0, 1)
    M = contact_matrix(p, 1).reshape(16, 16)
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    anti = np.zeros((16, 6))
    for i, (a, b) in enumerate(pairs):
        anti[4*a + b, i], anti[4*b + a, i] = 1/np.sqrt(2), -1/np.sqrt(2)
    unit = 1/(p.a*p.radius(1)**2*4*np.pi)
    expected = sorted([unit*(p.c_s - 3*p.c_t)]*3 + [unit*(p.c_s + p.c_t)]*3)
    assert np.allclose(np.linalg.eigvalsh(anti.T @ M @ anti), expected)


def one_body_matrix(p):
    """First-quantized one-body Hamiltonian from the stencil of Eq. (stencil)."""
    r = p.a*np.arange(1, p.n_r + 1)
    kin = HBARC**2/(2*p.m_n)
    lap = (2*np.eye(p.n_r) - np.eye(p.n_r, k=1) - np.eye(p.n_r, k=-1))/p.a**2
    L2 = np.diag([l*(l + 1.0) for l, _ in orbitals(p.l_max)])
    trap = p.m_n*p.omega**2/(2*p.n_nucleons*HBARC**2)*np.diag(r**2)
    no = len(L2)
    return np.kron(np.kron(kin*lap + trap, np.eye(no)) + np.kron(kin*np.diag(1/r**2), L2), np.eye(4))


def test_one_body_terms_against_stencil():
    p = params(2, 4)
    H = np.zeros((p.n_modes,)*2)
    for t in one_body_terms(p):
        (i,), (j,) = t.cre, t.ann
        H[i, j] = H[j, i] = t.coef
    assert np.allclose(H, one_body_matrix(p), rtol=1e-13, atol=1e-10)


@pytest.mark.parametrize("l_max,n_r", [(0, 3), (1, 2)])
def test_two_nucleon_matrix_against_first_quantization(l_max, n_r):
    """The list of terms and the potential between product states give the same two-nucleon matrix."""
    p = params(l_max, n_r)
    N, d = p.n_modes, p.modes_per_radius
    V = np.zeros((N,)*4)
    for n in range(n_r):
        for k in range(n_r):
            s1, s2 = slice(n*d, (n + 1)*d), slice(k*d, (k + 1)*d)
            V[s1, s2, s1, s2] += penalty_matrix(p, n + 1, k + 1)
        V[s1, s1, s1, s1] += contact_matrix(p, n + 1)
    h, one = one_body_matrix(p), np.eye(N)
    M = V + np.einsum('ac,bd->abcd', h, one) + np.einsum('ac,bd->abcd', one, h)
    ia, ib = np.triu_indices(N, 1)
    # <ab| M |cd> between normalized antisymmetric states
    exact = M[ia, ib][:, ia, ib] - M[ia, ib][:, ib, ia]

    index = {(a, b): i for i, (a, b) in enumerate(zip(ia.tolist(), ib.tolist()))}
    H = np.zeros_like(exact)
    for t in hamiltonian_terms(p):
        if len(t.cre) == 2:
            i, j = index[t.cre], index[t.ann]
            H[i, j] += t.coef
            if i != j:
                H[j, i] += t.coef
            continue
        (i,), (j,) = t.cre, t.ann
        for x, y in {(i, j), (j, i)}:
            for k in range(N):              # x^dag y on the state (y, k)
                if k in (x, y):
                    continue
                sign = (1 if y < k else -1)*(1 if x < k else -1)
                H[index[min(x, k), max(x, k)], index[min(y, k), max(y, k)]] += sign*t.coef
    assert np.abs(H - exact).max() < 1e-10

    # the full two-nucleon Hamiltonian commutes with J_z and J_x
    for J in angular_momentum_z_x(l_max):
        J = np.kron(np.eye(n_r), J)
        J2 = np.kron(J, one) + np.kron(one, J) if N <= 16 else None
        if J2 is not None:
            X = M.reshape(N*N, N*N)
            assert np.abs(X @ J2 - J2 @ X).max() < 1e-9


def test_term_convention():
    for t in hamiltonian_terms(params(1, 2)):
        assert t.cre <= t.ann and list(t.cre) == sorted(set(t.cre)) and list(t.ann) == sorted(set(t.ann))
