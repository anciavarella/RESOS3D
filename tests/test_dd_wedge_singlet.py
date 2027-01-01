"""Tests of rlm3d/dd_wedge_singlet.py against the exact evolution of dd_exact.py with three components."""
import numpy as np
import pytest

from rlm3d.dd_channels import channel_state, scattering_params, shells
from rlm3d.dd_exact import FourNucleons
from rlm3d.dd_wedge_singlet import SingletWedge


@pytest.mark.parametrize("a, L", [(4.0, 2), (4.0, 3), (3.0, 4)])
def test_states_hamiltonian_and_overlaps(a, L):
    p = scattering_params(a, L, 0)
    X, W = FourNucleons(p, 0), SingletWedge(p)
    dd, tp = shells(p, "dd0"), shells(p, "tp")
    f = [channel_state(p, "dd0", s) for s in dd]
    for s in tp:
        x = channel_state(p, "tp", s)
        assert np.allclose(W.triton(s), W.restrict(x), atol=1e-10*np.abs(x).max())
    c = np.random.default_rng(1).normal(size=len(dd))
    x, v = sum(y*z for y, z in zip(c, f)), W.state(c)
    assert np.allclose(v, W.restrict(x), atol=1e-12)
    x, v = x + channel_state(p, "tp", tp[1]), v + W.triton(tp[1])
    for _ in range(3):
        assert np.isclose(W.dot(v, v), np.vdot(x, x))
        exact = np.array([np.vdot(y, x) for y in f])
        assert np.allclose(W.overlaps(v), exact, atol=1e-10*np.abs(x).max()*p.n_sites**1.5)
        assert np.allclose(W.overlaps(v, 2), exact[:2], atol=1e-10*np.abs(x).max()*p.n_sites**1.5)
        v, x = W.apply(v), X.apply(x)
        assert np.allclose(v, W.restrict(x), atol=1e-10*np.abs(x).max())


@pytest.mark.parametrize("dtype, tol", [(float, 1e-8), (np.float32, 1e-4)])
def test_correlators(dtype, tol):
    p, t = scattering_params(3.0, 3, 0), np.linspace(0, 2, 9)
    dd, tp = shells(p, "dd0"), shells(p, "tp")
    x, final = channel_state(p, "tp", tp[1]), [channel_state(p, "dd0", s) for s in dd[:2]]
    exact = FourNucleons(p, 0).recursion(x, final, t_max=2).correlator(t)
    W = SingletWedge(p, dtype)
    c = W.recursion(W.triton(tp[1]), 2, 1e-9 if dtype is float else 1e-5, breakup=2).correlator(t)
    assert np.abs(c - exact).max() < tol
