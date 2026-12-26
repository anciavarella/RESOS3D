"""Pair operators with a mean field from the other pair (rlm3d/pair_field.py)."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.dd_separate import SeparateDeuterons
from rlm3d.exact4b import TwoDeuterons
from rlm3d.nd_estimator import lanczos
from rlm3d.nd_propagation import exact_correlators
from rlm3d.pair_coupling import pair_couplings
from rlm3d.pair_field import PairFields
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
