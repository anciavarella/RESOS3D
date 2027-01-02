"""Sparse evolution of the probe and correlators with a circuit (rlm3d/sparse_strings.py)."""
import numpy as np
import pytest
from scipy.linalg import expm

from rlm3d.exact_box import OpenBox
from rlm3d.operator_growth import OperatorGrowth
from rlm3d.operator_layers import LayeredEvolution, LayeredOperators
from rlm3d.operator_split import SplitCorrelator
from rlm3d.sparse_strings import NucleusCircuit, SparseProbe, spread
from .test_operator_growth import fock

G = (20.0, -15.654)


def probe(shape, q=(0.79, 0, 0)):
    box = OpenBox(shape, 2.0, G)
    return box, np.diag(box.probe(q)[0])


def test_strings_agree_with_the_fock_space():
    """The evolved operator of two components on three sites is that of the products of the gates in the Fock space."""
    box, theta = probe((3, 1, 1))
    f, dt, c = 0.3, 0.02, fock(6)
    n = [x.T @ x for x in c]
    site = [n[x] + n[3 + x] for x in range(3)]
    hop = [box.h[x, y]*(c[3*i + x].T @ c[3*i + y] + c[3*i + y].T @ c[3*i + x]) for x, y in ((0, 1), (1, 2)) for i in range(2)]
    V = sum(box.V[x, y]*(site[x] @ site[y] - (x == y)*site[x]) for x in range(3) for y in range(3))/2
    U = np.eye(64)
    for h in hop + [2*V] + hop[::-1]:
        U = expm(1j*dt/2*h) @ U
    O = sum(theta[x]*(site[x] - 2*f*np.eye(64)) for x in range(3))
    P = SparseProbe(box, 2, theta, f, dt, 10**6)
    single = [np.eye(64)]
    for _ in range(2):
        P.step()
        O = U @ O @ U.conj().T
    got = np.zeros((64, 64), complex)
    for key, value in zip(P.keys, P.values):
        string = np.eye(64)
        for m in range(6):
            string = string @ [single[0], (n[m] - f*np.eye(64))/np.sqrt(f*(1 - f)), c[m]/np.sqrt(f), c[m].T/np.sqrt(1 - f)][int(key) >> 2*m & 3]
        got += value*string
    assert np.allclose(got, O, atol=1e-10) and abs(P.lost) < 1e-10


@pytest.mark.parametrize("shape, C, n", [((4, 1, 1), 2, 2), ((3, 1, 1), 4, 2)])
def test_correlators(shape, C, n):
    """The ground state, the exact response, and the three forms of the correlator agree with those of the dense arrays, up to the error of the Trotter formula, which decreases as its second power."""
    box, theta = probe(shape)
    Y, X = NucleusCircuit(box, C, n, theta), SplitCorrelator(OperatorGrowth(box, C, theta), C*n, 0.4)
    assert np.isclose(Y.energy, X.X.solve((n,)*C)[0][0])
    e, w = Y.spectrum()
    exact = lambda t: np.sum(X.weights*np.exp(-1j*X.energies*t))
    assert np.isclose(np.sum(w*np.exp(-0.2j*e)), exact(0.2), atol=1e-6)
    size = {}
    for dt in (0.01, 0.005):
        P = SparseProbe(box, C, theta, 0.4, dt, 10**7)
        for _ in range(round(0.03/dt)):
            P.step()
        left, right = Y.factors(P)
        steps = round(0.04/dt)
        size[dt] = [abs(left @ Y.chi - exact(0.03)), abs(left @ right - exact(0.06)), abs(left @ Y.evolve(right, 0.04, steps) - exact(0.10))]
    C0 = X.weights.sum()
    assert np.max(size[0.01]) < 0.03*C0
    assert np.all(np.array(size[0.005]) < 0.35*np.array(size[0.01]))


def test_truncation_agrees_with_the_dense_evolution():
    """The error of the truncation is close to that of LayeredEvolution without layers for the same number of strings, and it vanishes for all strings. The two evolutions differ in the order of the hopping gates and in the truncation within a step."""
    box, theta = probe((4, 1, 1))
    X = OperatorGrowth(box, 2, theta)
    Z, Y = SplitCorrelator(X, 4, 0.5), NucleusCircuit(box, 2, 2, theta)
    exact, C0 = np.sum(Z.weights*np.exp(-0.16j*Z.energies)), Z.weights.sum()
    for size in (1000, 2000, 4900):
        A, B = LayeredEvolution(LayeredOperators(X, 0.5), 0.005, size), SparseProbe(box, 2, theta, 0.5, 0.005, size)
        for _ in range(16):
            A.step()
            B.step()
        a, (left, right) = Z.split(Z.matrix(A.operator(), np.eye(X.S.D)[Z.block])), Y.factors(B)
        assert len(B.keys) <= size
        a, b = abs(a - exact)/C0, abs(left @ right - exact)/C0
        assert abs(a - b) < 0.15*a if size < 4900 else max(a, b) < 1e-3


def test_dressed_strings():
    """Without a truncation the dressed strings give the exact correlator up to the error of the Trotter formula, and for s = t the bracket is Theta."""
    box, theta = probe((4, 1, 1))
    Y = NucleusCircuit(box, 2, 2, theta)
    e, w = Y.spectrum()
    exact, error = lambda t: np.sum(w*np.exp(-1j*e*t)), {}
    for s in (0.02, 0.01):
        P = SparseProbe(box, 2, theta, 0.4, s/4, 10**6)
        Q = P.dressed(s)                                                # the interaction commutes with Theta
        assert np.array_equal(np.sort(Q.keys), np.sort(P.keys)) and np.allclose(Q.values[np.argsort(Q.keys)], P.values[np.argsort(P.keys)])
        left, right = Y.dressed_factors(P.dressed(s), s)
        first = abs(left @ right - exact(2*s))
        for _ in range(8):
            P.step()
        left, right = Y.dressed_factors(P.dressed(s), s)
        error[s] = first, abs(left @ right - exact(6*s))
        plain = P.keys.copy()
        assert np.array_equal(plain, P.keys)
    # the error of one step of the formula decreases as the third power of s
    assert max(error[0.02]) < 0.02*w.sum()
    assert error[0.01][0] < 0.16*error[0.02][0] and error[0.01][1] < 0.16*error[0.02][1]
    assert np.isclose(spread(np.array([[0.0, 1.0], [1.0, 0.0]]), 0.3), np.cos(0.3) + np.sin(0.3))
