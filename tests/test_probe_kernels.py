"""The kernels for the evolution of the probe (rlm3d/probe_kernels.py) against the functions of rlm3d/probe_cubic.py."""
import numpy as np
import pytest

from rlm3d.alpha_cubic import potential
from rlm3d.cubic import CubicParams
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe, one_body
from rlm3d.probe_kernels import neighbors


def system(name):
    """h and V of the periodic box 3 x 3 x 3 or of an open box."""
    if name == "periodic":
        p = CubicParams(2.0, 3, 0.0, 0.0)
        return one_body(p), potential(p, (19.7, -26.4))
    box = OpenBox(*{"no contact": ((2, 2, 3), 2.0, (0.0, -9.978)), "open": ((2, 2, 2), 2.0, (20.0, -15.654))}[name])
    return box.h.astype(float), box.V.astype(float)


def random_input(N, seed=1):
    """theta, Y with the symmetry under the exchange of the nucleons, and a real symmetric rho."""
    rng = np.random.default_rng(seed)
    random = lambda *n: rng.normal(size=n) + 1j*rng.normal(size=n)
    Y, r = random(N, N, N, N), rng.normal(size=(N, N))
    return random(N, N), Y + Y.transpose(1, 0, 3, 2), r @ r.T/N**2


def difference(a, b):
    return np.abs(a - b).max()/max(np.abs(b).max(), 1e-300)


def test_neighbors():
    h, V = system("periodic")
    index, value = neighbors(V)
    dense = np.zeros_like(V)
    np.add.at(dense, (np.arange(27)[:, None], index), value)
    assert index.shape == (27, 7) and np.array_equal(dense, V) and np.array_equal(index[:, 0], np.arange(27))


@pytest.mark.parametrize("name", ["periodic", "no contact", "open"])
@pytest.mark.parametrize("field", [False, True])
def test_derivative(name, field):
    h, V = system(name)
    theta, Y, rho = random_input(len(h))
    rho = rho if field else None
    a, b = Probe(h, V, rho).derivative(theta, Y)
    out = np.full_like(Y, np.nan)
    c, d = Probe(h, V, rho, engine="numba").derivative(theta, Y, out)
    assert d is out and difference(d, b) < 1e-13
    assert difference(c, a) < 1e-13 if field else not c.any()


def test_a_general_potential():
    """All elements of V are different, so that an exchange of two indices is found."""
    N, rng = 5, np.random.default_rng(3)
    V = rng.normal(size=(N, N))*(rng.random((N, N)) < 0.6)
    V, h = V + V.T, np.eye(N)
    theta, Y, rho = random_input(N)
    for x, y in zip(Probe(h, V, rho, engine="numba").derivative(theta, Y), Probe(h, V, rho).derivative(theta, Y)):
        assert difference(x, y) < 1e-13


def test_assumptions():
    h, V = system("open")
    theta, Y, rho = random_input(8)
    phase = np.exp(0.1j*np.arange(8))
    for bad in (rho*phase[:, None]*phase.conj(), rho + 1e-3*np.triu(rho)):
        with pytest.raises(ValueError):
            Probe(h, V, bad, engine="numba")
    with pytest.raises(ValueError):
        Probe(h, V + 1e-3*np.triu(V, 1), rho, engine="numba")
    with pytest.raises(ValueError):
        Probe(h, V, rho, engine="other")


@pytest.fixture(scope="module")
def helium():
    """Box with 8 sites, the exact state of 4 nucleons, and the connected expectation value of the probe."""
    box = OpenBox((2, 2, 2), 2.0, (20.0, -15.654))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    theta, right, _ = box.probe((0, 0, 1.12))
    rho = X.density(psi)
    return box, theta, rho, X.expectation(psi, X.act(X.one_body(right), psi) - 4*np.sum(right*rho)*psi)


@pytest.mark.parametrize("field", [False, True])
def test_evolution(helium, field):
    """theta and Y of both engines for 60 steps, also if only a part of the times is given."""
    box, theta, rho, _ = helium
    a, b = (Probe(box.h, box.V, rho if field else None, engine=x) for x in ("numpy", "numba"))
    largest = 0
    for i, (x, y) in enumerate(zip(a.evolve(theta, 0.01, 60, 3), b.evolve(theta, 0.01, 60, 3))):
        largest = max(largest, np.abs(x[0] - y[0]).max(), np.abs(x[1] - y[1]).max())
    assert i == 20 and largest < 1e-12*max(1, np.abs(x[1]).max())
