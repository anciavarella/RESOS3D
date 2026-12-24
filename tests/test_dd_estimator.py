"""The LSZ reduction for two deuterons is tested with correlators of a known propagator and a known amplitude."""
import numpy as np
import pytest

from rlm3d.basis import HBARC, M_N, Params
from rlm3d.dd_estimator import effective_range, interpolate, k_cot_delta, momentum, project, run, spherical, threshold, variable, waves
from rlm3d.exact4b import TwoDeuterons
from rlm3d.four_body_continuum import TwoDeuterons as TwoDeuteronsContinuum
from rlm3d.nd_estimator import resolvent

CENTERS, WIDTH = np.arange(0, 25.1, 2.5), 1.875
E_0, S, Z = 0.1, 1.0, 2.0e8


def synthetic():
    """D0 for a pole with a constant residue, and D = D0 + D0 T D0 with T = h(k') t h(k), where h is linear in the variable x."""
    g, k = waves(CENTERS, WIDTH), np.linspace(0, 3.0, 1201)[1:]
    u = np.array([project(g, spherical(q)) for q in k]).T
    w = k**2*(k[1] - k[0])/(2*np.pi**2)

    def correlators(E, n=None):
        tau = Z/(E - E_0 - S*HBARC**2*k**2/(2*M_N))
        D0 = (u*w*tau) @ u.T
        v = (u*w*tau) @ (1 + 0.7*variable(k, E - E_0))
        return D0 + 2e-6*np.outer(v, v), D0
    return g, correlators


def test_momentum_and_amplitude_agree_with_the_continuum():
    exact = TwoDeuteronsContinuum(16, 14, 3)
    for E in (0.5, 0.5 + 1j):
        value, s_matrix, k = exact.k_cot_delta(E)
        assert momentum(E) == pytest.approx(k)
        assert s_matrix == pytest.approx(1 + 2j*k/(value - 1j*k))


def test_threshold():
    g, correlators = synthetic()
    e_0, s, z = threshold(correlators, g, 25.0)
    assert e_0 == pytest.approx(E_0, abs=0.03)
    assert s == pytest.approx(S, abs=0.03)
    assert z == pytest.approx(Z, rel=0.03)


def test_known_amplitude():
    g, correlators = synthetic()
    k = np.arange(1, 5)*np.pi/32
    for E in (0.25 + 1j, 1 + 1j):
        kz = momentum(E)
        f = -M_N/(2*np.pi*HBARC**2)*Z*2e-6*(1 + 0.7*variable(kz, E))**2
        assert k_cot_delta(correlators, g, k, E, E_0, Z, 1) == pytest.approx(1/f + 1j*kz, rel=0.1)


def test_interpolation_and_effective_range():
    k, E = np.arange(1, 6)*0.1, 0.5 + 1j
    x = variable(k, E)
    T = np.outer(1 + 2*x - x**2, 1 + 2*x - x**2)
    x0 = variable(momentum(E), E)
    assert interpolate(k, T, E, 2) == pytest.approx((1 + 2*x0 - x0**2)**2)
    energies = np.array([0.25 + 1j, 1 + 1j])
    assert effective_range(energies, -1/2.6 + 0.5*momentum(energies)**2/2) == pytest.approx((2.6, 0.5))


def test_recursion_agrees_with_the_matrix():
    p = Params(a=2.0, n_r=2, l_max=1, omega=4.0, c_s=0, c_t=0, n_nucleons=4)
    T = TwoDeuterons(p, np.full((2, 2), -900.0))
    out = run(T, [0.0, 3.0], 2.0, 60)
    H = np.array([T.apply(e) for e in np.eye(T.dim)])
    F_K = []
    b2 = HBARC**2/(4*p.m_n*p.omega)
    for c in (0.0, 3.0):
        F_K.append(T.multipoles(lambda x, y, z, c=c: (np.pi*b2)**-0.75*np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b2)
                                - (np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0)) - c)**2/8)))
    v = np.array([T.source(F) for F in F_K])
    exact = v @ np.linalg.solve((1 + 3j)*np.eye(T.dim) - H.T, np.array([T.project(x) for x in v]).T)
    rec = [(out["full_norm"][i], out["full_alpha"][i], out["full_beta"][i], out["full_left"][i]) for i in range(2)]
    assert np.allclose(np.array([resolvent(c, 1 + 3j) for c in rec]).T, exact, rtol=1e-8)
