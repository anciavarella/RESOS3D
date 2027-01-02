"""Evolution of the probe with the positions of the other nucleons fixed (rlm3d/probe_spectator.py)."""
from itertools import combinations, permutations

import numpy as np
import pytest

from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_spectator import SpectatorProbe


def brute(box, psi, chi, theta, t, order, hop=True):
    """The correlator from the state psi[x_1, ..., x_A] of A labeled nucleons, with the matrix of one or two nucleons for every configuration of the others. The state is normalized for labeled nucleons."""
    A, N, one = psi.ndim, box.N, np.eye(box.N)

    def part(moved):
        r = len(moved)
        f, g = (np.moveaxis(v, moved, range(r)).reshape(N**r, -1) for v in (psi, chi))
        rest = np.array(np.unravel_index(np.arange(f.shape[1]), (N,)*(A - r))) if A > r else np.zeros((0, 1), int)
        U = box.V[:, rest].sum(axis=1)                                      # [x, configuration]
        free, th = (box.h, theta) if r == 1 else (np.kron(box.h, one) + np.kron(one, box.h) + np.diag(box.V.ravel()), (theta[:, None] + theta[None]).ravel())
        U = U if r == 1 else (U[:, None] + U[None, :]).reshape(N*N, -1)
        out = 0
        for c in range(f.shape[1]):
            e, u = np.linalg.eigh(free + np.diag(U[:, c]))
            left, right = ((np.exp(-1j*np.outer(t, e))*(u.T @ v[:, c])) @ u.T for v in (f, g))
            out = out + np.sum(left.conj()*th*right, axis=1)
        return out
    single = sum(part((i,)) for i in range(A))
    return single if order == 1 else sum(part(p) for p in combinations(range(A), 2)) - (A - 2)*single


def labeled(X, v):
    """The state of labeled nucleons, in which the nucleons of each component are antisymmetric, for one or two nucleons in each component."""
    N, n = X.box.N, X.n
    M = np.zeros((X.D,) + (N,)*n)
    for i, s in enumerate(X.sets):
        for p in permutations(range(n)):
            M[(i, *(s[q] for q in p))] = np.linalg.det(np.eye(n)[list(p)])/np.sqrt(np.prod(np.arange(1, n + 1)))
    for q in range(4):
        v = np.moveaxis(np.tensordot(v, M, (q*n, 0)), range(v.ndim - 1, v.ndim - 1 + n), range(q*n, q*n + n))
    return v


def case(shape, n, g=(20.0, -15.654)):
    box = OpenBox(shape, 2.0, g)
    X = ExactNucleus(box, n)
    E, psi = X.ground_state()
    theta, right, _ = box.probe((0.4, 0.79, 0.79))
    chi = X.act(X.one_body(right), psi)
    chi = chi - np.sum(psi*chi)*psi
    return X, E, psi, chi, np.diag(theta)


@pytest.mark.parametrize("A, order", [(1, 1), (2, 2)])
def test_exact_for_few_nucleons(A, order):
    """The order 1 is exact for one nucleon and the order 2 for two nucleons."""
    box, rng, t = OpenBox((3, 1, 1), 2.0, (20.0, -15.654)), np.random.default_rng(0), np.linspace(0, 0.2, 5)
    psi, chi, theta = rng.normal(size=(3,)*A), rng.normal(size=(3,)*A), np.exp(1j*np.arange(3))
    H = box.h if A == 1 else np.kron(box.h, np.eye(3)) + np.kron(np.eye(3), box.h) + np.diag(box.V.ravel())
    th = theta if A == 1 else (theta[:, None] + theta[None]).ravel()
    e, u = np.linalg.eigh(H)
    left, right = ((np.exp(-1j*np.outer(t, e))*(u.T @ v.ravel())) @ u.T for v in (psi, chi))
    assert np.abs(brute(box, psi, chi, theta, t, order) - np.sum(left.conj()*th*right, axis=1)).max() < 1e-10


@pytest.mark.parametrize("shape, n, order", [((2, 2, 1), 1, 1), ((2, 2, 1), 1, 2), ((3, 1, 1), 2, 1), ((3, 1, 1), 2, 2)])
def test_against_labeled_nucleons(shape, n, order):
    """The sums over the numbers of the other nucleons against labeled nucleons for 4 nucleons on 4 sites and 8 nucleons on 3 sites."""
    X, _, psi, chi, theta = case(shape, n)
    t = np.array([0, 0.03, 0.2])
    one = SpectatorProbe(X, psi, chi).correlator(theta, t, order)
    other = brute(X.box, labeled(X, psi), labeled(X, chi.real) + 1j*labeled(X, chi.imag), theta, t, order)
    assert np.abs(one - other).max() < 1e-9*abs(one[0])
    assert one[0] == pytest.approx(np.vdot(chi, chi))


def test_first_error():
    """The correlator is exact without the interaction, and the error for the interaction starts with a higher power of the time for the order 2."""
    X, E, psi, chi, theta = case((3, 1, 1), 2, (0.0, 0.0))
    e, w = X.response(chi)
    t = np.linspace(0, 0.3, 4)
    assert np.abs(SpectatorProbe(X, psi, chi).correlator(theta, t) - np.exp(-1j*np.outer(t, e - E)) @ w).max() < 1e-9
    X, E, psi, chi, theta = case((2, 2, 2), 1)
    e, w = X.response(chi)
    P, t = SpectatorProbe(X, psi, chi), np.array([0.004, 0.008])
    power = []
    for order in (1, 2):
        error = np.abs(P.correlator(theta, t, order) - np.exp(-1j*np.outer(t, e - E)) @ w)
        power.append(np.log2(error[1]/error[0]))
    print(power)
    assert power[1] > power[0] + 0.5 and power[0] > 1.5
