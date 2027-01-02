"""Several layers of rotations and phases for the operators of the strings (rlm3d/operator_layers.py)."""
import numpy as np
import pytest

from rlm3d.exact_box import OpenBox
from rlm3d.operator_growth import OperatorGrowth
from rlm3d.operator_layers import LayeredEvolution, LayeredOperators


def build(C):
    box = OpenBox((3, 1, 1), 2.0, (20.0, -15.654))
    return OperatorGrowth(box, C, np.diag(box.probe((0.79, 0, 0))[0]))


@pytest.mark.parametrize("C", [2, 4])
def test_inverse_and_derivatives(C):
    X = build(C)
    Y, E, rng = LayeredOperators(X, 0.4), X.elements(0.1), np.random.default_rng(1)
    K, tau = Y.trotter(0.05, 2)
    p = Y.pack_layers(K, tau)
    p = p + 0.1*rng.normal(size=len(p))*np.append(np.ones(27), [0.1, 0.1])
    K, tau = Y.unpack_layers(p, 2)
    assert np.allclose(Y.pack_layers(K, tau), p)
    c = Y.layer_coefficients(E, K, tau)
    assert np.allclose(Y.undo(c, K, tau), Y.elements(Y.coefficients(E)), atol=1e-10)
    value, slope = Y.value(E, p, 2)
    assert np.isclose(value, np.log(np.sqrt(np.abs(c)**2 + 1e-12).sum()))
    for j in (0, 4, 8, 13, 20, 26, 27, 28):
        d = np.zeros(len(p))
        d[j] = 1e-5
        assert np.isclose(slope[j], (Y.value(E, p + d, 2)[0] - Y.value(E, p - d, 2)[0])/2e-5, rtol=2e-3, atol=2e-3)


def test_trotter_reference():
    """The remaining change of Theta is the error of the symmetric Trotter formula, which decreases as 1/L^2 and as t^3."""
    X = build(2)
    Y = LayeredOperators(X, 0.4)
    start = Y.coefficients(X.elements(0.0))
    error = lambda t, L: np.linalg.norm(Y.layer_coefficients(X.elements(t), *Y.trotter(t, L)) - start)
    assert abs(np.log2(error(0.02, 4)/error(0.02, 8)) - 2) < 0.1
    assert abs(np.log2(error(0.01, 2)/error(0.005, 2)) - 3) < 0.1


def test_optimization_does_not_increase_the_size():
    X = build(2)
    Y, E = LayeredOperators(X, 0.4), X.elements(0.1)
    start = Y.trotter(0.1, 1)
    K, tau, size = Y.optimize_layers(E, [start], 20)
    assert size < Y.value(E, Y.pack_layers(*start), 1)[0]
    assert np.isclose(size, Y.value(E, Y.pack_layers(K, tau), 1)[0])


def test_evolution():
    """Without a truncation all forms give Theta(t) up to the error of the Trotter formula, and with a truncation the lost weight does not decrease and the number of strings is limited."""
    X = build(2)
    Y, want = LayeredOperators(X, 0.4), X.elements(0.04)
    want = want - Y.elements(Y.coefficients(want))                      # the part proportional to 1
    error = {}
    for dt in (0.01, 0.005):
        for kind, layers in (("none", 0), ("fixed", 2), ("optimized", 1)):
            P = LayeredEvolution(Y, dt, 10**9, layers, kind, steps=3)
            for _ in range(round(0.04/dt)):
                P.step()
            error[kind, dt] = np.linalg.norm(P.operator() + want - X.elements(0.04))
            assert P.lost < 1e-10
    assert np.isclose(error["none", 0.01], error["fixed", 0.01]) and np.isclose(error["none", 0.01], error["optimized", 0.01])
    assert abs(np.log2(error["none", 0.01]/error["none", 0.005]) - 2) < 0.1
    P, lost = LayeredEvolution(Y, 0.01, 30, 1, "optimized", steps=5), [0.0]
    for _ in range(8):
        P.step()
        lost.append(P.lost)
        assert np.count_nonzero(P.c) < 45
    assert np.all(np.diff(lost) > -1e-12) and lost[-1] > 0
