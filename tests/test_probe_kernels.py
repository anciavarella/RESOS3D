"""The kernels for the evolution of the probe (rlm3d/probe_kernels.py) against the functions of rlm3d/probe_cubic.py."""
import numpy as np
import pytest

from rlm3d.alpha_cubic import Alpha, potential
from rlm3d.cubic import CubicParams
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import CK_A, CK_B, STABLE, Expectation, NucleusResponse, Probe, one_body
from rlm3d.probe_kernels import HOPPING, neighbors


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
    a, b = Probe(h, V, rho, engine="numpy").derivative(theta, Y)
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
    for x, y in zip(Probe(h, V, rho, engine="numba").derivative(theta, Y), Probe(h, V, rho, engine="numpy").derivative(theta, Y)):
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


@pytest.mark.parametrize("name", ["periodic", "no contact"])
@pytest.mark.parametrize("field", [False, True])
def test_hopping(name, field):
    """The derivative of the direct form against that of the interaction and the commutator with h."""
    h, V = system(name)
    N = len(h)
    if name != "periodic":
        h = h + np.diag(np.random.default_rng(2).normal(size=N))
    theta, Y, rho = random_input(N)
    rho = rho if field else None
    a, b = Probe(h, V, rho, engine="numpy").derivative(theta, Y)
    a = a + 1j*(h @ theta - theta @ h)
    b = b + 1j*(np.einsum("ka,alqp->klqp", h, Y, optimize=True) + np.einsum("la,kaqp->klqp", h, Y, optimize=True)
                - np.einsum("klap,aq->klqp", Y, h, optimize=True) - np.einsum("klqa,ap->klqp", Y, h, optimize=True))
    c, d = Probe(h, V, rho, engine="numba", picture="direct").derivative(theta, Y)
    assert difference(c, a) < 1e-12 and difference(d, b) < 1e-12


def test_sparse_h():
    """The elements of h above the threshold are those of the stencil, and the others are errors of rounding."""
    for L in (3, 4):
        p = CubicParams(2.0, L, 0.0, 0.0)
        h, (index, value) = one_body(p), neighbors(one_body(p), HOPPING)
        dense = np.zeros_like(h)
        np.add.at(dense, (np.arange(L**3)[:, None], index), value)
        assert index.shape[1] == 7 and np.abs(dense - h).max() < 1e-12
        assert np.allclose(value[:, 0], 6*p.hopping) and np.allclose(value[:, 1:], -p.hopping)


def test_direct_form(helium):
    """The correlator of both integrators against the interaction picture with a smaller step. The error is of fourth order."""
    box, theta, rho, ex = helium
    C = lambda dt, **x: np.array([ex(*y) for y in Probe(box.h, box.V, rho, engine="numba", **x).evolve(theta, dt, round(0.6/dt), round(0.02/dt))])
    ref = C(0.0025)
    for scheme in STABLE:
        a, b = (np.abs(C(dt, picture="direct", scheme=scheme) - ref).max()/abs(ref[0]) for dt in (0.01, 0.005))
        assert a < 1e-2 and b < a/12, (scheme, a, b)


def test_stability():
    """The limits of the integrators for a real frequency, and the error for a larger step."""
    def growth(scheme, x):
        y, change = 1, 0
        if scheme == "rk4":
            return abs(1 + 1j*x - x**2/2 - 1j*x**3/6 + x**4/24)
        for a, b in zip(CK_A, CK_B):
            change = a*change + 1j*x*y
            y = y + b*change
        return abs(y)
    for scheme, limit in STABLE.items():
        assert max(growth(scheme, x) for x in np.linspace(0, limit, 500)) < 1 + 1e-9 and growth(scheme, 1.01*limit) > 1.001
    h, V = system("open")
    P = Probe(h, V, random_input(8)[2], engine="numba", picture="direct")
    with pytest.raises(ValueError):
        next(P.evolve(np.eye(8), 1.01*STABLE["rk4"]/P.largest_frequency(), 1))
    for bad in (dict(engine="numpy", picture="direct"), dict(engine="numba", scheme="ck45"), dict(engine="numba", picture="other")):
        with pytest.raises(ValueError):
            Probe(h, V, **bad)


@pytest.mark.parametrize("options", [dict(), dict(picture="direct"), dict(picture="direct", scheme="ck45")])
def test_single_precision(helium, options):
    """The arrays are in single precision at all times, and the correlator differs by less than 1e-4 of C(0)."""
    box, theta, rho, ex = helium
    C = []
    for dtype in (complex, np.complex64):
        value = Expectation(ex.one, ex.two.astype(dtype))
        P, c = Probe(box.h, box.V, rho, engine="numba", dtype=dtype, **options), []
        for a, Y in P.evolve(theta, 0.01, 60, 2):
            assert a.dtype == Y.dtype == dtype
            c.append(value(a, Y))
        C.append(np.array(c))
    assert 0 < np.abs(C[1] - C[0]).max() < 1e-4*abs(C[0][0])
    with pytest.raises(ValueError):
        Probe(box.h, box.V, rho, engine="numpy", dtype=np.complex64)


def test_response_with_options():
    """NucleusResponse with the default and with all options, for the exact state in a periodic box with 8 sites."""
    X = Alpha(CubicParams(2.0, 2, 0.0, 0.0), (-20.0, -5.0))
    f = X.ground_state()[1]
    a, b, c = (NucleusResponse(X, f, (0, 0, 1), options=x) for x in (None, dict(engine="numba"), dict(engine="numba", picture="direct", dtype=np.complex64)))
    assert c.values["exact"][0].two.dtype == np.complex64
    ref = a.correlators(2, True, 0.005, 20)["exact"]
    assert np.abs(b.correlators(2, True, 0.005, 20)["exact"] - ref).max() < 1e-11*np.abs(ref).max()
    assert np.abs(c.correlators(2, True, 0.005, 20)["exact"] - ref).max() < 1e-4*np.abs(ref).max()


def random_pairs(N, seed=4):
    """A real density of two nucleons with the symmetries under the exchange of the nucleons and of the two states."""
    G = np.random.default_rng(seed).normal(size=(N,)*4)
    G = G + G.transpose(1, 0, 3, 2)
    return G + G.transpose(2, 3, 0, 1)


@pytest.mark.parametrize("name", ["periodic", "no contact", "open"])
def test_pairs(name):
    """The contraction with the density of two nucleons and the derivative with it, also in the direct form."""
    h, V = system(name)
    N = len(h)
    theta, Y, rho = random_input(N)
    G = random_pairs(N)
    P, Q = Probe(h, V, rho, 2, G, engine="numpy"), Probe(h, V, rho, 2, G, engine="numba")
    assert difference(Q.kernels.one_from_three(Y), P.one_from_three(Y)) < 1e-12
    a, b = P.derivative(theta, Y)
    c, d = Q.derivative(theta, Y)
    assert difference(c, a) < 1e-12 and difference(d, b) < 1e-13
    e = Probe(h, V, rho, 2, G, engine="numba", picture="direct").derivative(theta, Y)[0]
    assert difference(e - 1j*(h @ theta - theta @ h), a) < 1e-12
    with pytest.raises(ValueError):
        Probe(h, V, rho, 2, G*(1 + 1e-3j), engine="numba")


def test_pairs_general():
    """The same without the symmetry of G under the exchange of the two states and for different elements of V."""
    N, rng = 5, np.random.default_rng(3)
    V, G = rng.normal(size=(N, N))*(rng.random((N, N)) < 0.5), rng.normal(size=(N,)*4)
    V, G = V + V.T, G + G.transpose(1, 0, 3, 2)
    theta, Y, rho = random_input(N)
    P, Q = (Probe(np.eye(N), V, rho, 2, G, engine=x) for x in ("numpy", "numba"))
    assert difference(Q.derivative(theta, Y)[0], P.derivative(theta, Y)[0]) < 1e-12


def test_default_engine():
    """The kernels are the default for 27 or more sites and for the options that require them, and they are not used for the rank 1."""
    small, large = system("open"), system("periodic")
    assert Probe(*small).kernels is None and Probe(*large).kernels is not None and Probe(*large, engine="numpy").kernels is None
    assert Probe(*small, picture="direct").kernels is not None and Probe(*small, dtype=np.complex64).kernels is not None
    assert Probe(*large, rank=1).kernels is None
