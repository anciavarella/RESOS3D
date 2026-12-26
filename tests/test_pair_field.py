"""Pair operators with a mean field from the other pair (rlm3d/pair_field.py)."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.dd_separate import SeparateDeuterons
from rlm3d.exact4b import TwoDeuterons
from rlm3d.nd_estimator import lanczos
from rlm3d.nd_propagation import exact_correlators
from rlm3d.pair_coupling import pair_couplings
from rlm3d.pair_field import FastPairFields, PairFields, PairRankThree
from rlm3d.separate_field import derivative
from rlm3d.tuning import E_DEUTERON
from tests.test_exact4b import wave

DT, STEPS = 0.01, 12


@pytest.fixture(scope="module")
def system():
    p = Params(a=2.0, n_r=2, l_max=1, omega=1.0, c_s=0, c_t=0, n_nucleons=4)
    T = TwoDeuterons(p, pair_couplings(p, E_DEUTERON))
    F_K = [T.multipoles(wave(k)) for k in (0.2, 0.5)]
    source, times = np.array([T.deuteron_source(F, T.deuterons()) for F in F_K]), [0.0, DT*STEPS]
    exact = np.array([2*exact_correlators(lanczos(T.apply, T.project(x), source, 60), times, False) for x in source]).transpose(1, 2, 0)
    return T, source, times, exact/exact[0, 0, 0], PairFields(T, F_K)


def test_rank_4_is_exact_and_rank_3_without_a_field_is_weight_4(system):
    T, source, times, exact, P = system
    four = SeparateDeuterons(T, source).correlators(times)[2]
    assert np.abs(P.correlator(4, "second", DT, STEPS, STEPS) - exact).max() < 1e-4
    c = P.correlator(3, "none", DT, STEPS, STEPS)
    assert np.abs(c - four/four[0, 0, 0]).max() < 1e-4
    assert np.abs(c - exact).max() > 1e-3                   # the truncation has an error that is resolved by this test


def test_field_does_not_change_the_correlator_at_first_order(system):
    """The contractions of the removed terms cancel their expectation value, so that the error starts at a higher order in time."""
    T, source, _, _, P = system
    times = [0.0, 0.01, 0.02]
    exact = 2*exact_correlators(lanczos(T.apply, T.project(source[0]), source[:1], 60), times, False)[:, 0]
    error = np.abs(P.correlator(3, "second", 0.0025, 8, 4)[:, 0, 0] - exact/exact[0])
    assert error[0] < 1e-12 and error[2] > 3*error[1]


@pytest.mark.parametrize("total", [(0, 0), (1, 1)])
def test_equation_of_motion_of_the_fast_form(system, total):
    T, _, _, _, P = system
    R, rng = PairRankThree(P.S, P.modes, T.p), np.random.default_rng(0)
    N, m, q = R.N, R.m, R.parity
    random = lambda *n: rng.normal(size=n) + 1j*rng.normal(size=n)
    x, y, r = random(N, N), random(N, N, N, N), random(N, N)
    x = (x + x.T)*((m[:, None] + m == total[0]) & ((q[:, None] + q) % 2 == total[1]))
    k, i, j, n = np.ix_(*[np.arange(N)]*4)
    y = (y - y.transpose(0, 2, 1, 3))*((m[i] + m[j] + m[n] - m[k] == total[0]) & ((q[i] + q[j] + q[n] + q[k]) % 2 == total[1]))
    r = (r + r.conj().T)*((m[:, None] == m) & (q[:, None] == q))/3
    full = np.where(R.species[:, None] == R.species, r[np.ix_(R.orbital, R.orbital)], 0)
    for rho, top in ((None, 3), (r, 4)):
        R.set(rho, total)
        a, b = R.tensors(*R.derivative(x, y)), derivative(P.S, 2, R.tensors(x, y), 3, top, None if rho is None else full)
        for rank in (2, 3):
            assert np.abs(a[rank] - b[rank]).max() < 1e-12*np.abs(b[rank]).max()


def test_fast_correlator(system):
    T, _, _, _, P = system
    Q = FastPairFields(T, T.multipoles(wave(0.2)))
    for field in ("none", "second", "both"):
        assert np.abs(Q.correlator(field, DT, STEPS, STEPS) - P.correlator(3, field, DT, STEPS, STEPS)[:, 0, 0]).max() < 1e-9
