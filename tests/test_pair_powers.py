"""Tests of the powers of separately evolved pairs (pair_powers.py)."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.pair_blocks import NucleonPairs
from rlm3d.pair_powers import PairPowers


def system(n_r, l_max, pairs):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    c = np.array([-900.0, -1500.0, -1100.0, -1300.0, -1200.0])[:n_r]
    return p, c, PairPowers(p, c, pairs)


@pytest.mark.parametrize("n_r, l_max, pairs", [(4, 0, 3), (5, 0, 2), (1, 1, 3)])
def test_agreement_with_all_amplitudes(n_r, l_max, pairs):
    p, c, B = system(n_r, l_max, pairs)
    Q, x, t = NucleonPairs(p, c, pairs), B.source(pairs), 0.12
    y = Q.source()
    sink = Q.antisymmetrize(y)
    norm, norm_y = np.sum(x*x), np.sum(sink*y)
    exact = np.sum(sink*Q.evolve(y.astype(complex), tuple(range(2*pairs)), t))/norm_y
    assert np.sum(x*B.evolve(x.ravel(), (pairs, pairs), t).reshape(x.shape))/norm == pytest.approx(exact, abs=1e-10)
    for rank in range(2, min(2*pairs, 5) + 1):
        terms = list(B.coefficients(t/2, 2, rank))[-1]
        assert np.sum(x*B.power(terms, pairs))/norm == pytest.approx(np.sum(sink*Q.product(y, t, rank))/norm_y, abs=1e-10)


def test_all_ranks_are_exact_for_four_pairs():
    _, _, B = system(5, 0, 4)
    x, t = B.source(4), 0.1
    terms = list(B.coefficients(t, 1, 8))[-1]
    assert np.allclose(B.power(terms, 4), B.evolve(x.ravel(), (4, 4), t).reshape(x.shape), atol=1e-10*np.linalg.norm(x))
    lower = {q: R for q, R in terms.items() if sum(q) <= 2}
    assert not np.allclose(B.power(lower, 4), B.power(terms, 4), atol=1e-6*np.linalg.norm(x))
