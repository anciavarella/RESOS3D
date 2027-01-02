"""Tests of scripts/measure_dd_singlet.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from measure_dd_singlet import recursion, unitary_form  # noqa: E402
from rlm3d.dd_channels import channel_state, scattering_params, shells  # noqa: E402
from rlm3d.dd_exact import FourNucleons  # noqa: E402
from rlm3d.dd_wedge_singlet import SingletWedge  # noqa: E402


def test_correlators_of_both_channels():
    p, t = scattering_params(4.0, 3, 0), np.linspace(0, 2, 7)
    dd, tp = shells(p, "dd0")[:2], shells(p, "tp")[1:3]
    W, states = SingletWedge(p), [channel_state(p, "dd0", s) for s in dd] + [channel_state(p, "tp", s) for s in tp]
    duals = [W.dual(W.triton(s)) for s in tp]
    for i in (1, 2):
        exact = FourNucleons(p, 0).recursion(states[i], states, t_max=2).correlator(t)
        start = W.state(np.eye(len(W.shells))[1]) if i == 1 else W.triton(tp[0])
        assert np.abs(recursion(W, start, duals, 2, 2, 1e-9).correlator(t) - exact).max() < 1e-8


def test_unitary_form():
    """A real symmetric kappa gives a unitary and symmetric S, and the amplitudes are recovered from it."""
    rng = np.random.default_rng(3)
    kappa, rho = rng.normal(size=(2, 2)), np.array([0.3, 0.8])
    kappa += kappa.T
    rho_z = rho*(1 + 0.2j)
    t = np.linalg.inv(kappa + 1j*np.pi*np.diag(rho_z))
    found, S = unitary_form(t, rho_z, rho)
    assert np.allclose(found, kappa)
    assert np.allclose(S.conj().T @ S, np.eye(2)) and np.allclose(S, S.T)
