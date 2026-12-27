"""Exact state of several nucleons in a small box (rlm3d/exact_box.py)."""
import numpy as np
import pytest

from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import determinant, determinant_energy, hartree_fock
from .helpers import Fock


@pytest.mark.parametrize("n", [1, 2])
def test_against_the_fock_space(n):
    """Hamiltonian, ground state, response, and expectation values with 3 sites and 4 n nucleons against matrices of all 12 modes."""
    box, rng = OpenBox((3, 1, 1), 2.0, (12.0, -40.0)), np.random.default_rng(0)
    X = ExactNucleus(box, n)
    F, N = Fock(12), 3
    number = [F.cd[j] @ F.c[j] for j in range(12)]
    H = sum(box.h[x, y]*(F.cd[4*x + s] @ F.c[4*y + s]) for x in range(N) for y in range(N) for s in range(4))
    H = H + sum(box.V[i//4, j//4]*(number[i] @ number[j]) for i in range(12) for j in range(i + 1, 12))
    diagonal = np.array([x.diagonal().real for x in number])
    use = np.flatnonzero(np.all([diagonal[s::4].sum(axis=0) == n for s in range(4)], axis=0))
    e, u = np.linalg.eigh(H.toarray()[np.ix_(use, use)])
    E, psi = X.ground_state()
    assert E == pytest.approx(e[0]) and np.sum(psi**2) == pytest.approx(1)
    theta, right, J = box.probe((0.3, 0, 1.1))
    full = np.zeros(2**12, complex)
    full[use] = u[:, 0]
    act = lambda A, v: sum(A[k, m]*(F.cd[4*k + s] @ (F.c[4*m + s] @ v)) for k in range(N) for m in range(N) for s in range(4))
    y, w = X.response(X.act(X.one_body(right), psi))
    chi = act(right, full)
    assert w.sum() == pytest.approx(np.vdot(chi, chi).real) and np.sum(w*y) == pytest.approx(np.vdot(chi, H @ chi).real)
    random = lambda *k: rng.normal(size=k) + 1j*rng.normal(size=k)
    A, Y = random(N, N), random(N, N, N, N)
    for M in (right, J):
        chi = act(M, full)
        value = np.vdot(full, act(A, chi))
        for k in range(N):
            for l in range(N):
                for s in range(4):
                    for r in range(4):
                        bra = F.c[4*l + r] @ (F.c[4*k + s] @ full)
                        for m in range(N):
                            for o in range(N):
                                value += Y[k, l, m, o]/2*np.vdot(bra, F.c[4*o + r] @ (F.c[4*m + s] @ chi))
        assert X.expectation(psi, X.act(X.one_body(M), psi))(A, Y) == pytest.approx(value, rel=1e-9)
    rho = X.density(psi)
    assert np.trace(rho) == pytest.approx(n) and np.abs(rho - rho.T).max() < 1e-12


def test_bound_and_weak_interaction():
    """The determinant has a larger energy than the exact state, and its expectation value agrees with the exact one without an interaction."""
    box = OpenBox((2, 2, 2), 2.0, (0.0, 0.0))
    X = ExactNucleus(box, 1)
    E, psi = X.ground_state()
    phi, bound = hartree_fock(box.h, box.V, 1, np.eye(8)/8)
    assert bound == pytest.approx(E) and bound == pytest.approx(determinant_energy(box.h, box.V, phi @ phi.T))
    theta, right, _ = box.probe((0, 0, 1.0))
    a, b = X.expectation(psi, X.act(X.one_body(right), psi)), determinant(phi @ phi.T, right)
    assert np.abs(a.one - b.one).max() < 1e-7 and np.abs(a.two - b.two).max() < 1e-7
    box = OpenBox((2, 2, 2), 2.0, (20.0, -15.0))
    assert hartree_fock(box.h, box.V, 2, np.eye(8)/4)[1] >= ExactNucleus(box, 2).ground_state()[0]


def test_correlated_state():
    """The energy is that of the state, is between the exact one and that of the determinant, and it does not exceed the energy of the determinant without an interaction."""
    box = OpenBox((2, 2, 1), 2.0, (20.0, -15.0))
    X = ExactNucleus(box, 2)
    phi = np.linalg.eigh(box.h + 0.1*np.diag(np.arange(4)))[1][:, :2]
    E, psi, _, log = X.correlated_state(phi)
    assert np.sum(psi**2) == pytest.approx(1) and np.sum(psi*X.apply(psi)) == pytest.approx(E)
    assert X.ground_state()[0] <= E + 1e-8 and E < determinant_energy(box.h, box.V, phi @ phi.T) - 1
    # without the pair functions the state is the determinant
    free = ExactNucleus(OpenBox((2, 2, 1), 2.0, (0.0, 0.0)), 2)
    psi = free.correlated_state(np.linalg.eigh(free.box.h + 0.1*np.diag(np.arange(4)))[1][:, :2])[1]
    assert np.sum(psi*free.apply(psi)) <= determinant_energy(free.box.h, free.box.V, phi @ phi.T) + 1e-8
