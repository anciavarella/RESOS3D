"""Evolution of the probe with all operators of rank 3 (rlm3d/probe_rank3.py)."""
from itertools import permutations

import numpy as np
import pytest

from rlm3d import probe_contraction as pc
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Expectation, hopping
from rlm3d.probe_rank3 import TripleProbe, distinct_state, hopping_three, third_from_two, two_from_three
from .test_probe_truncation import fock_state, spin_orbitals


def symmetric(X):
    """The sum over the permutations of the nucleons."""
    R = X.ndim//2
    return sum(X.transpose(*p, *(R + i for i in p)) for p in permutations(range(R)))


def random(rng, *n):
    return rng.normal(size=n) + 1j*rng.normal(size=n)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_derivative_against_general_contractions(engine):
    """The derivative against the general contractions of the terms of rank 4 as one array with the factor of the interaction, for random densities."""
    N, rng = 3, np.random.default_rng(0)
    V = OpenBox((3, 1, 1), 2.0, (20.0, -15.654)).V
    theta, Y, Z = random(rng, N, N), symmetric(random(rng, *(N,)*4)), symmetric(random(rng, *(N,)*6))
    rho = rng.normal(size=(N, N))
    rho, G, T = rho + rho.T, symmetric(rng.normal(size=(N,)*4)), symmetric(rng.normal(size=(N,)*6))
    lam = pc.pair_cumulant(G, rho)
    lam3 = pc.triple_cumulant(T, rho, lam)
    at = lambda i, j: V.reshape([N if q in (i, j) else 1 for q in range(7)])
    z = [((1j/6)*(sum(at(i, 3) for i in range(3)) - sum(at(3, 4 + i) for i in range(3)))*Z[:, :, :, None], (0, 1, 2, 3), (3,))]             # [k, l, m, x, k', l', m']
    close = lambda a, b: np.abs(a - b).max() < 1e-11*np.abs(b).max()
    P = TripleProbe(np.zeros((N, N)), V, rho, G, T, engine)
    W = symmetric(pc.single(z, 4, rho))
    assert close(P.field_three(Z), W)
    assert close(two_from_three(Z, rho), pc.symmetric(pc.single([(Z/6, (0, 1, 2))], 3, rho)))
    assert close(third_from_two(V, Y), symmetric(np.einsum("klxop,xy->klxopy", pc.third_rank(V, Y)[0], np.eye(N))))
    free = TripleProbe(np.zeros((N, N)), V, engine=engine).derivative(theta, Y, Z)
    assert not np.any(free[0])
    for P, pairs, triples in ((TripleProbe(np.zeros((N, N)), V, rho, engine=engine), 0, 0), (TripleProbe(np.zeros((N, N)), V, rho, G, engine=engine), 1, 0), (P, 1, 1)):
        d = P.derivative(theta, Y, Z)
        assert close(d[2] - free[2], W)
        assert close(d[1] - free[1], pc.symmetric(pairs*pc.pairs(z, 4, lam) - pc.double(z, 4, rho)))
        one = pc.contract(z, 4, pc.triples(4), rho) - pairs*pc.contract(z, 4, pc.mixed(4), rho, lam) + triples*pc.contract(z, 4, pc.triple_blocks(4), lam3=lam3)
        assert close(d[0], one)
        assert close(d[2], symmetric(d[2])/6) and close(d[1], symmetric(d[1])/2)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_three_nucleons(engine):
    """The rank 3 without a field against the exact evolution of three nucleons with different components."""
    box, rng = OpenBox((2, 2, 1), 2.0, (20.0, -15.654)), np.random.default_rng(1)
    N, h, V, I = box.N, box.h, box.V, np.eye(box.N)
    big = lambda A: sum(np.einsum("ab,cd,ef->acebdf", *[A if j == i else I for j in range(3)]).reshape(N**3, N**3) for i in range(3))
    x = np.indices((N,)*3).reshape(3, -1)
    e, U = np.linalg.eigh(big(h) + np.diag(V[x[0], x[1]] + V[x[0], x[2]] + V[x[1], x[2]]))
    both = lambda a: sum(a.transpose(p) for p in permutations(range(3)))
    left, right = both(random(rng, N, N, N)), both(random(rng, N, N, N))
    theta, X, _ = box.probe((0.3, 0.79, 0.4))
    value, chi, dt = Expectation(*distinct_state(left, right, X)), big(X) @ right.ravel(), 0.0025
    for i, y in enumerate(TripleProbe(h, V, engine=engine).evolve(theta, dt, 80)):
        if i % 40 == 0:
            u = (U*np.exp(-1j*e*i*dt)) @ U.conj().T
            exact = left.ravel().conj() @ u.conj().T @ big(theta) @ u @ chi
            assert abs(value(*y) - exact) < 1e-5*abs(exact)
    assert np.abs(y[2]).max() > 0.01


def test_densities_of_three_nucleons():
    """The density of three nucleons of ExactNucleus and its cumulant against the Fock space, and the expectation value of an operator of rank 3 from all contractions with rho, lam, and lam3."""
    N, M, rng = 3, 12, np.random.default_rng(2)
    box = OpenBox((3, 1, 1), 2.0, (20.0, -15.654))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    F, full = fock_state(box)
    one = [F.c[a] @ full for a in range(M)]
    two = [[F.c[b] @ one[a] for b in range(M)] for a in range(M)]
    T = np.array([[[F.c[c] @ two[a][b] for c in range(M)] for b in range(M)] for a in range(M)]).reshape(M**3, -1)
    D = (T @ T.T).reshape((M,)*6)                                     # <c^dag_a c^dag_b c^dag_c c_f c_e c_d>
    rho, G, three = X.density(psi).real, X.expectation(psi, psi).two.real, X.expectation_three(psi, psi).real
    Z = random(rng, *(N,)*6)
    assert np.sum(Z*three) == pytest.approx(np.sum(spin_orbitals(Z, 3)*D))
    # one nucleon in each of three components
    modes = [4*np.arange(N) + s for s in range(3)]
    lam = pc.pair_cumulant(G, rho)
    lam3 = pc.triple_cumulant(three, rho, lam)
    distinct = np.einsum("ko,lp,mq->klmopq", rho, rho, rho) + np.einsum("ko,lmpq->klmopq", rho, lam) + np.einsum("lp,kmoq->klmopq", rho, lam) + np.einsum("mq,klop->klmopq", rho, lam) + lam3
    assert np.abs(distinct - D[np.ix_(*modes, *modes)]).max() < 1e-10
    assert np.abs(lam3).max() > 1e-3
    z = [(Z, (0, 1, 2))]
    value = pc.contract(z, 3, pc.triples(3), rho) + pc.contract(z, 3, pc.mixed(3), rho, lam) + pc.contract(z, 3, pc.triple_blocks(3), lam3=lam3)
    assert value == pytest.approx(np.sum(Z*three))


def test_expectation_of_rank_3():
    """The array three of the Expectation against the sum over the fourth nucleon for one nucleon in each component, and its sum over one nucleon for two nucleons in each component."""
    box, rng = OpenBox((2, 2, 1), 2.0, (20.0, -15.654)), np.random.default_rng(3)
    N = box.N
    X = ExactNucleus(box, 1)
    both = lambda a: sum(a.transpose(p) for p in permutations(range(4)))
    left, right = both(random(rng, *(N,)*4)), both(random(rng, *(N,)*4))
    three = X.expectation_three(left, right)
    assert np.abs(three - 24*np.einsum("klmx,opqx->klmopq", left.conj(), right)).max() < 1e-10*np.abs(three).max()
    X = ExactNucleus(box, 2)
    u = np.linalg.qr(rng.normal(size=(X.D, 3)))[0]
    left, right = both(np.einsum("abcd,ia,jb,kc,ld->ijkl", rng.normal(size=(3,)*4), u, u, u, u)), both(np.einsum("abcd,ia,jb,kc,ld->ijkl", rng.normal(size=(3,)*4), u, u, u, u))
    base = X.expectation(left, right)
    three = X.expectation_three(left, right)
    assert np.abs(np.einsum("klmopm->klop", three) - 6*base.two).max() < 1e-10*np.abs(base.two).max()
    assert np.abs(three - three.transpose(1, 0, 2, 4, 3, 5)).max() < 1e-10*np.abs(three).max() and np.abs(three - three.transpose(2, 1, 0, 5, 4, 3)).max() < 1e-10*np.abs(three).max()


@pytest.mark.parametrize("n", [1, 2])
def test_derivative_for_a_determinant(n):
    """For a determinant the derivative of the correlator with the replacement of the terms of rank 4 is the exact one, as in test_probe_truncation.py for the rank 2."""
    box, rng = OpenBox((2, 2, 1), 2.0, (20.0, -15.654)), np.random.default_rng(0)
    X, N = ExactNucleus(box, n), box.N
    phi = np.linalg.eigh(box.h + 0.3*np.diag(rng.normal(size=N)))[1][:, :n]
    u = np.array([np.linalg.det(phi[list(s)]) for s in X.sets])
    psi = np.einsum("a,b,c,d->abcd", u, u, u, u)
    psi /= np.sqrt(np.sum(psi**2))
    rho = phi @ phi.T
    chi = X.act(X.one_body(box.probe((0.3, 0.79, 0.4))[1]), psi)
    chi = chi - np.vdot(psi, chi)*psi
    o = (random(rng, N, N), symmetric(random(rng, *(N,)*4)), symmetric(random(rng, *(N,)*6)))

    def value(left, right, o):
        base = X.expectation(left, right)
        return Expectation(base.one, base.two, X.expectation_three(left, right))(*o)
    exact = 1j*(value(X.apply(psi), chi, o) - value(psi, X.apply(chi), o))
    d = list(TripleProbe(box.h, box.V, rho).derivative(*o))
    a, b = hopping(box.h, o[0], o[1])
    d = (d[0] + a, d[1] + b, d[2] + hopping_three(box.h, o[2]))
    assert abs(value(psi, chi, d) - exact) < 1e-9*abs(exact)
    # the determinant has no correlated parts
    T = X.expectation_three(psi, psi).real
    assert np.abs(pc.triple_cumulant(T, rho, np.zeros((N,)*4))).max() < 1e-10


@pytest.mark.parametrize("shape, n", [((2, 2, 1), 1), ((5, 1, 1), 2), ((3, 2, 1), 2), ((5, 1, 1), 3), ((3, 2, 1), 4)])
def test_expectation_from_the_other_sites(shape, n):
    """The array three from the sums over the other sites of each component against the one from the products with the operators of one nucleon, for random states with n nucleons in each component."""
    X, rng = ExactNucleus(OpenBox(shape, 2.0, (20.0, -15.654)), n), np.random.default_rng(4)
    both = lambda a: sum(a.transpose(p) for p in permutations(range(4)))
    real, left, right = both(rng.normal(size=(X.D,)*4)), both(random(rng, *(X.D,)*4)), both(random(rng, *(X.D,)*4))
    for a in (real, left):
        old, new = X.expectation_three_from_two(a, right), X.expectation_three(a, right)
        assert np.abs(old).max() > 1 and np.abs(new - old).max() < 1e-11*np.abs(old).max()


def densities(N, rng):
    """Random densities of one, two, and three nucleons with the symmetries that the kernels assume."""
    r = rng.normal(size=(N, N))
    return r @ r.T/N**2, symmetric(rng.normal(size=(N,)*4))/N**2, symmetric(rng.normal(size=(N,)*6))/N**3


@pytest.mark.parametrize("system, kind", [("general", 0), ("general", 1), ("general", 3), ((2, 2, 2), 0), ((2, 2, 2), 1), ((2, 2, 2), 2), ((3, 2, 2), 1)])
def test_kernels(system, kind):
    """The derivative of the two engines for random input without a field (0), with rho (1), with lam (2), and with lam3 (3). All elements of the general interaction are different, so that an exchange of two indices is found."""
    rng = np.random.default_rng(5)
    if system == "general":
        V = rng.normal(size=(4, 4))*(rng.random((4, 4)) < 0.6)
        V, h = V + V.T, np.eye(4)
    else:
        box = OpenBox(system, 2.0, (20.0, -15.654))
        h, V = box.h, box.V
    N = len(V)
    d = [x if i < kind else None for i, x in enumerate(densities(N, rng))]
    o = random(rng, N, N), symmetric(random(rng, *(N,)*4)), symmetric(random(rng, *(N,)*6))
    P, Q = (TripleProbe(h, V, *d, engine) for engine in ("numpy", "numba"))
    out = np.full((N,)*6, np.nan, complex)
    a, b = P.derivative(*o), Q.derivative(*o, out)
    assert b[2] is out and P.kernels is None
    for x, y in zip(a, b):
        assert np.abs(x - y).max() <= 1e-12*np.abs(x).max()


def test_evolution_with_the_kernels():
    """The evolution in place against that with numpy and against single steps, also for a negative step and if only a part of the times is given."""
    box, rng = OpenBox((2, 2, 2), 2.0, (20.0, -15.654)), np.random.default_rng(6)
    rho, theta = densities(8, rng)[0], box.probe((0.0, 0.79, 0.3))[0]
    P, Q = (TripleProbe(box.h, box.V, rho, engine=engine) for engine in ("numpy", "numba"))
    assert TripleProbe(box.h, box.V, rho).kernels is not None and TripleProbe(np.eye(4), np.eye(4)).kernels is None
    for dt in (0.005, -0.005):
        count = 0
        for x, y in zip(P.evolve(theta, dt, 12, 4), Q.evolve(theta, dt, 12, 4)):
            count += 1
            assert all(np.abs(a - b).max() <= 1e-12*max(1, np.abs(a).max()) for a, b in zip(x, y))
        assert count == 4 and np.abs(y[2]).max() > 1e-4
    e, w = P.levels
    u = (w*np.exp(-0.5j*e*0.005)) @ w.conj().T
    for a, b in zip(P.step(x, 0.005, u), Q.step(x, 0.005, u)):
        assert np.abs(a - b).max() <= 1e-12*np.abs(a).max()
    with pytest.raises(ValueError):
        TripleProbe(box.h, box.V, rho, engine="other")


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_rank_3_without_its_own_interaction(engine):
    """With separate=True a product of three one-body operators is evolved as the product of the operators that are evolved with h + U, and the terms of the ranks 2 and 1 are those of the full rank 3."""
    from itertools import permutations

    from rlm3d.probe_rank3 import hopping_three, third_from_two
    rng, N = np.random.default_rng(3), 4
    h, V, rho = (x + x.T for x in rng.normal(size=(3, N, N)))
    one, zero = rng.normal(size=(3, N, N)) + 1j*rng.normal(size=(3, N, N)), np.zeros((N,)*4, complex)
    U = 4*np.diag(V @ np.diag(rho)) - V*rho
    product = lambda x: sum(np.einsum("ad,be,cf->abcdef", x[i], x[j], x[k]) for i, j, k in permutations(range(3)))
    Z = product(one)
    full, P = (TripleProbe(h, V, rho, engine=engine, separate=x) for x in (False, True))
    a, b = full.derivative(np.zeros((N, N), complex), zero, Z), P.derivative(np.zeros((N, N), complex), zero, Z)
    assert np.abs(a[0] - b[0]).max() < 1e-10 and np.abs(a[1] - b[1]).max() < 1e-10
    moved = [1j*((h + U) @ x - x @ (h + U)) for x in one]
    expected = sum(product([moved[j] if i == j else one[j] for j in range(3)]) for i in range(3))
    assert np.abs(b[2] + hopping_three(h, Z) - expected).max() < 1e-9*np.abs(expected).max()
    assert np.abs(a[2] - b[2]).max() > 1e-2*np.abs(expected).max()
    Y = rng.normal(size=(N,)*4) + 0j
    Y = Y + Y.transpose(1, 0, 3, 2)
    assert np.abs(P.derivative(one[0], Y, 0*Z)[2] - third_from_two(V, Y)).max() < 1e-10
