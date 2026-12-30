"""Division of the time between the two operators and one-body frames for truncated expansions of the evolved probe (rlm3d/operator_split.py)."""
import numpy as np
import pytest

from rlm3d.exact_box import OpenBox
from rlm3d.operator_growth import OperatorGrowth, schmidt, traceless
from rlm3d.operator_split import FRAMES, MovingOperators, SplitCorrelator, Truncation, frame_hamiltonian


def build(shape, C, scale=1.0):
    box = OpenBox(shape, 2.0, (20.0, -15.654))
    return OperatorGrowth(box, C, np.diag(box.probe((0.79, 0, 0))[0]), scale)


@pytest.mark.parametrize("shape, C, A", [((4, 1, 1), 2, 4), ((3, 1, 1), 4, 8)])
def test_without_truncation_all_forms_are_exact(shape, C, A):
    X = build(shape, C)
    Y = SplitCorrelator(X, A, 0.4)
    for t in (0.0, 0.1, 0.5):
        want = np.sum(Y.weights*np.exp(-1j*Y.energies*t))
        for frame in FRAMES:
            h = frame_hamiltonian(X, frame, 0.4)
            assert np.isclose(Y.direct(Y.matrix(*Y.coefficients(t, h))), want, atol=1e-10)
            assert np.isclose(Y.split(Y.matrix(*Y.coefficients(t/2, h))), want, atol=1e-10)


def test_frames():
    """The weights of the ranks do not depend on the frame, and without the interaction Theta'(t) is Theta in the frame of the hopping."""
    X = build((4, 1, 1), 2)
    Y, first = SplitCorrelator(X, 4, 0.3), None
    for frame in FRAMES:
        c, _ = Y.coefficients(0.2, frame_hamiltonian(X, frame, 0.3))
        rank = np.bincount(X.rank.ravel(), weights=np.abs(c.ravel())**2)
        first = rank if first is None else first
        assert np.allclose(rank, first)
    free = build((4, 1, 1), 2, 0.0)
    Y = SplitCorrelator(free, 4, 0.3)
    assert np.allclose(Y.coefficients(0.3, free.box.h)[0], Y.coefficients(0.0)[0], atol=1e-12)
    # the first change of Theta' is caused by the field for a small interaction
    small = build((4, 1, 1), 2, 1e-4)
    Y, start = SplitCorrelator(small, 4, 0.3), SplitCorrelator(small, 4, 0.3).coefficients(0.0)[0]
    one = lambda frame: np.linalg.norm((Y.coefficients(0.3, frame_hamiltonian(small, frame, 0.3))[0] - start)[small.rank == 1])
    assert one("field") < 1e-2*one("hopping")


def test_truncation():
    """The truncated expansions agree with the omitted weights, with the contributions of the terms, and with a direct selection of the strings."""
    X = build((4, 1, 1), 2)
    Y = SplitCorrelator(X, 4, 0.3)
    c, back = Y.coefficients(0.2)
    assert np.allclose(c, traceless(X.coefficients(X.elements(0.2), 0.3)))
    T, v = Truncation(X, c, (0, 1)), X.functional(4, 0.3)[0]
    s, parts = schmidt(X.blocks(sites=(0, 1)), c, v)
    assert np.allclose(T.schmidt**2, s)
    for k in (2, 13, 60):
        if s[k - 1] - s[k] > 1e-8*s[k]:
            kept = T.keep("bond", k)
            assert np.isclose(np.sum(np.abs(c - kept)**2), s[k:].sum())
            assert np.isclose(Y.direct(Y.matrix(kept, back)), parts[:k].sum(), atol=1e-10)
    kept = T.keep("strings", 100)
    assert 100 <= np.count_nonzero(kept) < 120 and np.abs(kept[kept != 0]).min() >= np.abs(c[kept == 0]).max()
    assert T.keep("bond", 10**6) is None
    assert np.allclose(T.keep("bond", len(T.schmidt)), c)


def test_moving_operators():
    """The transformation can be inverted and conserves the norm, one string remains without the hopping, the rotation agrees with the frame of the hopping, and the optimization does not increase the number of strings."""
    X = build((3, 1, 1), 2)
    Y, rng = MovingOperators(X, 0.3), np.random.default_rng(0)
    E = X.elements(0.1)
    K = rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3))
    K = (K + K.conj().T)/5
    assert np.allclose(Y.unpack(Y.pack(K, 0.2))[0], K)
    c, plain = Y.coefficients(E, K, 0.04), Y.coefficients(E)
    back = Y.elements(c, K, 0.04) - Y.elements(plain)
    assert np.allclose(back, 0, atol=1e-10) and np.isclose(np.linalg.norm(c), np.linalg.norm(plain))
    assert np.allclose(Y.coefficients(E, 0.1*X.box.h), SplitCorrelator(X, 2, 0.3).coefficients(0.1, X.box.h)[0])
    # a one-body operator c^dag_0 c_1 + c^dag_1 c_0 of the first component that is evolved with the interaction only
    table = np.zeros((X.S.D, X.S.D), complex)
    index = [i for i, x in enumerate(X.S.strings) if x in (((0,), (1,), ()), ((1,), (0,), ()))]
    table[index, 0] = 1.0
    start = Y.elements(table)
    moved = start*np.exp(1j*0.05*Y.difference)
    assert np.sum(np.abs(Y.coefficients(moved)) > 1e-10) > 2 and np.sum(np.abs(Y.coefficients(moved, None, 0.05)) > 1e-10) == 2
    zero = np.zeros((3, 3))
    size = Y.size(E)
    assert Y.size(E, *Y.optimize(E, [(zero, 0.05)])) < min(size, Y.size(E, None, 0.05)) + 1e-12
