"""Tests of the separately evolved products c c (pair_blocks.py)."""
import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.basis import Params
from rlm3d.dd_propagation import DeuteronPairs, pair_source, separate_pairs
from rlm3d.factorized import FourNucleons
from rlm3d.pair_blocks import NucleonPairs, PairBlocks, truncated_product


@pytest.fixture(scope="module")
def system():
    p = Params(a=2.0, n_r=2, l_max=1, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    c = np.tile([-900.0, -1500.0], (2, 1))
    B = PairBlocks(p, c)
    return p, c, B, [B.prepare(q) for q in range(len(B.labels))]


def test_exact_correlators():
    p = Params(a=2.0, n_r=2, l_max=1, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    c, t = np.array([[-900.0, -1500.0], [-1200.0, -1700.0]]), 0.3
    B, S = PairBlocks(p, c), pair_source(p, c)
    A, x = DeuteronPairs(p, c, S), B.source()
    exact = A.source @ expm_multiply(-1j*t*A.hamiltonian(), A.source.astype(complex))
    assert np.sum(x*B.evolve(x, t)) == pytest.approx(exact, abs=1e-10)
    assert B.disconnected(t) == pytest.approx(separate_pairs(p, c, S, t, 1, exact=True)[1], abs=1e-10)


def test_product_of_all_ranks_is_exact(system):
    _, _, B, prepared = system
    x, t = B.source(), 0.3
    states, counts, _ = truncated_product(B, prepared, t, [0.0])
    assert np.allclose(states[0], B.evolve(x, t), atol=1e-11)
    half = truncated_product(B, prepared, t/2, [0.0])[0][0]
    assert np.sum(half*half) == pytest.approx(np.sum(x*B.evolve(x, t)), abs=1e-11)
    assert (counts > 0).all()


@pytest.mark.parametrize("ranks, n_max", [((2,), 0), ((2, 3), 1)])
def test_lower_ranks_agree_with_the_evolution_of_all_amplitudes(system, ranks, n_max):
    p, c, B, prepared = system
    Q, x, t = FourNucleons(p, c[0]), B.source(), 0.2
    y = Q.source(0.2, 4.0)
    expected = np.sum(4*Q.antisymmetrize(y)*Q.factorized(y, t, n_max, "pair"))
    assert np.sum(x*truncated_product(B, prepared, t, [0.0], ranks)[0][0]) == pytest.approx(expected, abs=1e-10)


def test_the_error_decreases_with_the_cutoff(system):
    _, _, B, prepared = system
    exact = B.evolve(B.source(), 0.3)
    states, counts, _ = truncated_product(B, prepared, 0.3, [1e-2, 1e-3, 1e-5])
    err = [np.linalg.norm(x - exact) for x in states]
    assert err[2] < err[1] < err[0] and err[2] < 1e-3
    assert np.all(np.diff(counts.sum((1, 2))) > 0)


def test_three_pairs():
    p = Params(a=2.0, n_r=4, l_max=0, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    c, t = np.array([-900.0, -1500.0, -1100.0, -1300.0]), 0.1
    Q = NucleonPairs(p, c, 3)
    x = Q.source()
    exact = Q.evolve(x.astype(complex), tuple(range(6)), t)
    assert np.allclose(Q.product(x, t, 6), exact, atol=1e-10)
    sink = Q.antisymmetrize(x)
    assert np.allclose(Q.antisymmetrize(sink), sink)
    assert abs(np.sum(sink*(Q.product(x, t, 4) - exact))) > 1e-6
    two, four = NucleonPairs(p, c, 2), FourNucleons(p, c)
    y = two.source()
    assert np.allclose(two.antisymmetrize(y), four.antisymmetrize(y))
    assert np.allclose(two.product(y, t, 3), four.factorized(y, t, 1, "pair"), atol=1e-11)
