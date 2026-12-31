"""Tests of rlm3d/dd_wedge.py against the exact evolution of dd_exact.py without the symmetry."""
import numpy as np
import pytest

from rlm3d.dd_channels import breakup_energies, channel_state, scattering_params, shells
from rlm3d.dd_exact import FourNucleons, Overlaps
from rlm3d.dd_wedge import Wedge


@pytest.mark.parametrize("a, L", [(4.0, 2), (4.0, 3), (2.0, 4)])
def test_states_hamiltonian_and_overlaps(a, L):
    p = scattering_params(a, L, 2)
    X, W, F = FourNucleons(p, 2), Wedge(p), Overlaps(p)
    s = shells(p, "dd")
    c = np.random.default_rng(1).normal(size=len(s))
    x = sum(y*channel_state(p, "dd", q) for y, q in zip(c, s))
    v = W.state(c)
    assert np.allclose(v, W.restrict(x), atol=1e-12)
    for _ in range(3):
        assert np.isclose(W.dot(v, v), np.vdot(x, x))
        transform = []
        y = X.apply(x, transform)
        assert np.allclose(W.overlaps(v), F(x, transform), atol=1e-9*np.abs(x).max()*p.n_sites**1.5)
        v, x = W.apply(v), y
        assert np.allclose(v, W.restrict(x), atol=1e-10*np.abs(x).max())
    assert np.allclose(W.breakup_energies(), breakup_energies(p)[1])


@pytest.mark.parametrize("dtype, tol", [(float, 1e-8), (np.float32, 1e-4)])
def test_correlators(dtype, tol):
    p, t = scattering_params(3.0, 3, 2), np.linspace(0, 2, 9)
    s = shells(p, "dd")
    x = channel_state(p, "dd", s[1])
    exact = FourNucleons(p, 2).recursion(x, Overlaps(p), t_max=2).correlator(t)
    W = Wedge(p, dtype)
    c = W.recursion(W.state(np.eye(len(s))[1]), 2, 1e-9 if dtype is float else 1e-5).correlator(t)
    assert np.abs(c - exact).max() < tol
