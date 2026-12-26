"""Neutron-deuteron correlators from separately evolved operators c(t) (rlm3d/nd_separate.py)."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.nd_estimator import NeutronDeuteron
from rlm3d.nd_separate import OperatorQuartet, RankTwo, SeparateQuartet
from rlm3d.pair_coupling import pair_couplings
from rlm3d.separate_field import SparseSectors, fast_derivative
from rlm3d.tuning import E_DEUTERON


@pytest.fixture(scope="module")
def nd():
    p = Params(a=2.0, n_r=2, l_max=1, omega=4.0, c_s=0, c_t=0, n_nucleons=3)
    return NeutronDeuteron(p, [0.2, 0.4]).set_coupling(pair_couplings(p, E_DEUTERON))


def sources(nd, deuteron):
    return nd.extended_pairs([E_DEUTERON + 1.5*nd.p.omega]*2) if deuteron else None


@pytest.mark.parametrize("deuteron", [False, True])
def test_weight_3_agrees_with_operators_and_weight_5_is_exact(nd, deuteron):
    s, dt, n = sources(nd, deuteron), 0.005, 40
    Q, O, times = SeparateQuartet(nd, s), OperatorQuartet(nd, s), dt*np.array([0, 20, 40])
    weight3, _ = Q.truncated(times)
    exact, _ = Q.exact(times, 60)
    scale = np.abs(exact[0]).max()
    v = O.correlator(False, dt, n, 20)
    factor = exact[0, 0, 0]/v[0, 0, 0]           # normalization of the modes
    assert np.abs(factor*v - weight3).max() < 1e-4*scale
    assert np.abs(weight3 - exact)[-1].max() > 1e-2*scale          # the truncation has an error that is resolved by this test
    O.sectors = SparseSectors(O.terms, len(O.modes), 3)
    assert np.abs(factor*O.correlator(False, dt, n, 20, rank=3) - exact).max() < 1e-4*scale


def test_state_gives_the_same_correlator(nd):
    Q, t = SeparateQuartet(nd), [0.15]
    x, A = next(Q.states(t)), np.array([nd.T.antisymmetrize(v) for v in Q.sources])
    assert np.allclose(3*x @ A.T, Q.truncated(t)[0][0], atol=1e-10*np.abs(A @ A.T).max())
    # the error of the half-time form is smaller, since each operator is evolved for half of the time
    exact = Q.exact(t, 60)[0][0]
    assert np.abs(Q.half_time(t)[0] - exact).max() < np.abs(Q.truncated(t)[0][0] - exact).max()


def test_disconnected_correlator_without_penalty():
    p = Params(a=2.0, n_r=3, l_max=2, omega=1e-5, c_s=0, c_t=0, n_nucleons=3)
    N = NeutronDeuteron(Params(a=2.0, n_r=3, l_max=2, omega=1.0, c_s=0, c_t=0, n_nucleons=3), [0.2, 0.4]).set_coupling(pair_couplings(p, E_DEUTERON))
    M = NeutronDeuteron(p, [0.2]).set_coupling(pair_couplings(p, E_DEUTERON))
    Q = SeparateQuartet(M, N.sources)
    times = np.array([0.3, 1.0])
    exact = Q.exact(times, 150)[1]
    assert np.abs(Q.truncated(times)[1] - exact).max() < 1e-6*np.abs(N.sources @ N.sources.T).max()


@pytest.mark.parametrize("field", [False, True])
def test_equation_of_motion_with_the_field(nd, field):
    S = OperatorQuartet(nd).sectors
    R, rng = RankTwo(S), np.random.default_rng(0)
    n = R.N
    x, z = R.start(0), rng.normal(size=(n,)*3) + 1j*rng.normal(size=(n,)*3)
    x[1], x[2] = rng.normal(size=n) + 0j, z - z.transpose(0, 2, 1)
    r = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    rho = r + r.conj().T if field else None
    R.set_field(rho)
    a, b = R.tensors(R.derivative(x)), fast_derivative(S, R.tensors(x), 2, rho)
    for k in (1, 2):
        assert np.abs(a[k] - b[k]).max() < 1e-11*np.abs(b[k]).max()
