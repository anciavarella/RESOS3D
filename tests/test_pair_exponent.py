"""Tests of the evolution with a truncated exponent (pair_exponent.py)."""
import numpy as np
import pytest

from rlm3d import pair_exponent
from rlm3d.basis import Params
from rlm3d.pair_exponent import ExponentialEvolution
from rlm3d.pair_powers import PairPowers


def system(n_r, l_max, pairs):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    return PairPowers(p, np.array([-900.0, -1500.0, -1100.0, -1300.0, -1200.0])[:n_r], pairs)


@pytest.mark.parametrize("n_r, l_max", [(5, 0), (1, 1)])
def test_lift_of_the_interaction(n_r, l_max):
    B = system(n_r, l_max, 3)
    U = ExponentialEvolution(B)
    for q in ((2, 1), (1, 3), (3, 3)):
        free = [B.hamiltonian(q[0], 0)[0].toarray(), B.hamiltonian(q[1], 0)[0].toarray()]
        free = np.kron(free[0], np.eye(len(free[1]))) + np.kron(np.eye(len(free[0])), free[1])
        assert np.allclose(U.lift(U.v, (1, 1), q).toarray(), B.hamiltonian(*q)[0].toarray() - free, atol=1e-11)


def test_exact_for_the_nucleons_of_the_exponent():
    B, t = system(4, 0, 2), 0.11
    x = B.source(1)
    exact = B.evolve(x.ravel(), (1, 1), t).reshape(x.shape)
    assert np.allclose(ExponentialEvolution(B).evolve(x, 1, t, 1)[0], exact, atol=1e-11)
    x = B.source(2)
    exact = B.evolve(x.ravel(), (2, 2), t).reshape(x.shape)
    assert np.allclose(ExponentialEvolution(B, order=4).evolve(x, 2, t, 1)[0], exact, atol=1e-11)
    assert not np.allclose(ExponentialEvolution(B).evolve(x, 2, t, 1)[0], exact, atol=1e-6)


@pytest.mark.parametrize("kind, order", [("trotter", 2), ("exponent", 2), ("exponent", 3), ("exponent", 4)])
def test_unitarity_and_convergence(kind, order):
    B, t = system(5, 0, 3), 0.1
    U, x = ExponentialEvolution(B, kind, order), B.source(3)
    exact, err = B.evolve(x.ravel(), (3, 3), t).reshape(x.shape), []
    for n in (4, 8):
        y, phase = U.evolve(x, 3, t/n, n)
        assert np.linalg.norm(y) == pytest.approx(np.linalg.norm(x), rel=1e-11) and phase < 3
        err.append(np.linalg.norm(y - exact))
    low, high = (3.8, 4.5) if order == 2 else (14, 19)       # second order for two nucleons and fourth order with the terms of three nucleons
    assert low < err[0]/err[1] < high
    assert np.allclose(U.evolve(x, 3, t/4, 4, record=True)[0][-1], U.evolve(x, 3, t/4, 4)[0])


def test_the_two_exponentials_agree(monkeypatch):
    B = system(5, 0, 3)
    x = B.source(3)
    y = ExponentialEvolution(B).evolve(x, 3, 0.1, 2)[0]
    monkeypatch.setattr(pair_exponent, "DENSE", 0)
    assert np.allclose(ExponentialEvolution(B).evolve(x, 3, 0.1, 2)[0], y, atol=1e-10)
