"""Relation of the truncations of rlm3d/probe_cubic.py to the linearized equations for the densities, with independent matrices on 8 sites (CLOSURE_PLAN.md, "Records").

The coefficients of the operator are dual to the densities, d<Theta>/dt = sum theta' <O>. Therefore, the generator of the truncated operator has to be the transpose of that of the densities, linearized about the nucleus.
"""
from itertools import permutations, product

import numpy as np
import pytest

from rlm3d.exact_box import OpenBox
from rlm3d.probe_cubic import COMPONENTS, Probe, generator_matrix, hartree_fock

BOX = OpenBox((2, 2, 2), 2.0, (20.0, -15.654))
N = 8


def mean_field(rho):
    """d rho/dt of time-dependent Hartree-Fock for rho[k, k'] = <c^dag_k c_k'> of one component, with the direct and the exchange term."""
    F = BOX.h + np.diag(COMPONENTS*BOX.V @ np.diag(rho)) - BOX.V*rho.T
    return 1j*(F.T @ rho - rho @ F.T)


@pytest.mark.parametrize("n", [1, 4])
def test_rank_one_is_the_linearized_mean_field(n):
    """The rank 1 with the field for a random density, and its frequencies for a Hartree-Fock determinant of 4 or 16 nucleons against the matrices A and B of the random phase approximation."""
    rng = np.random.default_rng(0)
    rho = rng.normal(size=(N, N))
    rho = rho + rho.T
    M = generator_matrix(Probe(BOX.h, BOX.V, rho, 1))
    L = np.zeros((N*N, N*N), complex)
    for i in range(N*N):
        d = np.zeros(N*N)
        d[i] = 1
        d = d.reshape(N, N)
        L[:, i] = ((mean_field(rho + d) - mean_field(rho - d))/2).ravel()          # exact, since the function is quadratic
    assert np.abs(M - L.T).max() < 1e-10
    starts = [np.linalg.eigh(BOX.h + 20*np.diag(rng.normal(size=N)))[1][:, :n] for _ in range(6)] + [np.linalg.eigh(BOX.h)[1][:, :n]]
    phi = min((hartree_fock(BOX.h, BOX.V, n, u @ u.T) for u in starts), key=lambda x: x[1])[0]
    rho = phi @ phi.T
    F = BOX.h + np.diag(COMPONENTS*BOX.V @ np.diag(rho)) - BOX.V*rho
    e, u = np.linalg.eigh(F)
    assert np.abs(u[:, :n] @ u[:, :n].T - rho).max() < 1e-6
    # excitations that are a singlet of the components, with V(ab, cd) = sum over x and y of a(x) b(x) V[x, y] c(y) d(y)
    v = np.einsum("xp,xq,xy,yr,ys->pqrs", u, u, BOX.V, u, u, optimize=True)
    pairs = [(p, h) for p in range(n, N) for h in range(n)]
    A = np.array([[(e[p] - e[h])*((p, h) == (q, g)) + COMPONENTS*v[p, h, g, q] - v[p, q, g, h] for q, g in pairs] for p, h in pairs])
    B = np.array([[COMPONENTS*v[p, h, q, g] - v[p, g, q, h] for q, g in pairs] for p, h in pairs])
    rpa = np.linalg.eigvals(np.block([[A, B], [-B, -A]]))
    own = np.linalg.eigvals(1j*generator_matrix(Probe(BOX.h, BOX.V, rho, 1)))
    # the other eigenvalues of the generator are those of the operators within the occupied or the empty orbitals
    for x in rpa:
        assert np.abs(own - x).min() < 1e-5
    assert len(rpa) == 2*len(pairs) and np.abs(rpa.imag).max() < 1e-6


def three_body(Y, rho, G):
    """sum over the components of (1/2) (V_kx + V_lx - V_k'x - V_l'x) Y[k, l, k', l'] <c^dag_ks c^dag_ls' c^dag_xs'' c_xs'' c_l's' c_k's>, with the density of three nucleons that has no cumulant.

    The density is the antisymmetrized product of three rho plus that of rho and lambda for the 8 sites and each choice of the components.
    """
    V, C = BOX.V, COMPONENTS
    lam = G - C*C*np.einsum("km,lo->klmo", rho, rho) + C*np.einsum("ko,lm->klmo", rho, rho)
    # a singlet of the components has lambda(ks ls', k'u l'u') = a[k, l, k', l'] delta_su delta_s'u' - a[k, l, l', k'] delta_su' delta_s'u
    a = (4*lam + lam.transpose(0, 1, 3, 2))/60
    weight = V[:, None, None, None, :] + V[None, :, None, None, :] - V[None, None, :, None, :] - V[None, None, None, :, :]
    z, total = np.einsum("klmo,klmox->klmox", Y, weight)/2, 0
    upper, lower = "klx", "mox"
    for s in product(range(C), repeat=3):
        for p in permutations(range(3)):
            sign = np.linalg.det(np.eye(3)[list(p)])
            if all(s[i] == s[p[i]] for i in range(3)):
                total = total + sign*np.einsum("klmox," + ",".join(upper[i] + lower[p[i]] for i in range(3)) + "->", z, rho, rho, rho, optimize=True)
        for i in range(3):              # the nucleon that is contracted with rho, and the two others with lambda
            j, r = [q for q in range(3) if q != i]
            for t in range(3):
                c, d = [q for q in range(3) if q != t]
                sign = (-1)**(i + t)
                if s[i] == s[t]:
                    for first, second, factor in ((c, d, 1), (d, c, -1)):
                        if s[j] == s[first] and s[r] == s[second]:
                            total = total + sign*factor*np.einsum(f"klmox,{upper[i]}{lower[t]},{upper[j]}{upper[r]}{lower[first]}{lower[second]}->", z, rho, a, optimize=True)
    return total


def test_rank_two_is_the_linearized_equation_without_the_cumulant_of_three_nucleons():
    """The replacement of the rank 2 with lambda against the derivative of the term with three nucleons with respect to rho and G, for random densities, operators, and perturbations."""
    rng = np.random.default_rng(1)

    def densities():
        rho, G = rng.normal(size=(N, N)), rng.normal(size=(N,)*4)
        return rho + rho.T, G + G.transpose(1, 0, 3, 2)
    rho, G = densities()
    G = G + G.transpose(2, 3, 0, 1)
    d_rho, d_G = densities()
    Y = rng.normal(size=(N,)*4)
    Y = Y + Y.transpose(1, 0, 3, 2)
    zero = np.zeros((N, N))
    own = [x - y for x, y in zip(Probe(BOX.h, BOX.V, rho, 2, G).derivative(zero, Y), Probe(BOX.h, BOX.V, None, 2).derivative(zero, Y))]
    value = COMPONENTS*np.sum(own[0]*d_rho) + np.sum(own[1]*d_G)/2
    step = 1e-20                                    # the derivative from the imaginary part, without a difference of large numbers
    other = 1j*np.imag(three_body(Y, rho + 1j*step*d_rho, G + 1j*step*d_G))/step
    assert value == pytest.approx(other, rel=1e-9)
    # without lambda the field gives a different derivative
    field = [x - y for x, y in zip(Probe(BOX.h, BOX.V, rho, 2).derivative(zero, Y), Probe(BOX.h, BOX.V, None, 2).derivative(zero, Y))]
    assert abs(COMPONENTS*np.sum(field[0]*d_rho) + np.sum(field[1]*d_G)/2 - other) > 1e-3*abs(other)
