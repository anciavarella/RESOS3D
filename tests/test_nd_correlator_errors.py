"""Tests of the linear form of the LSZ reduction in scripts/nd_correlator_errors.py."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from nd_correlator_errors import Correlators, compute, interpolation  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.nd_estimator import NeutronDeuteron, on_shell_exchange  # noqa: E402
from rlm3d.nd_propagation import exact_correlators  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    path = tmp_path_factory.mktemp("nd")/"small.npz"
    compute(argparse.Namespace(a=2.0, l_max=2, wall=10.0, momenta=3, steps=80), path)
    p = Params(a=2.0, n_r=5, l_max=2, omega=1.0, c_s=0, c_t=0, n_nucleons=3)
    N = NeutronDeuteron(p, np.arange(1, 4)*np.pi/18).set_coupling(pair_couplings(p, E_DEUTERON)).run(80)
    return Correlators(path), N


def test_amplitude_and_interpolation(small):
    C, N = small
    X = ThreeBody("quartet")
    for E in (0.5 + 1j, 3 + 6j):
        G, conn, P = C.reduction(E)
        T = P @ conn @ P.T
        T = (T + T.T)/2
        assert np.allclose(T, N.amplitude(E, float(C.e0)), rtol=1e-8)
        w, c = interpolation(C.k, E, X)
        f = c + X.scattering_amplitude(w @ T @ w)
        assert 1/f + 1j*X.momentum(E) == pytest.approx(on_shell_exchange(C.k, E, X, T), rel=1e-8)


def test_finite_time(small):
    C, N = small
    t = np.linspace(0, 1.0, 4001)
    c = np.array([exact_correlators(x, t, True) for x in N.full]).transpose(1, 2, 0)
    assert np.allclose(c[0], C.initial(), rtol=1e-8)
    y = np.exp(1j*(0.5 + 4j + C.e0 + 1.5)*t)[:, None, None]*c
    simpson = np.ones(len(t))
    simpson[1:-1:2], simpson[2:-1:2] = 4, 2
    assert np.allclose(-1j*np.tensordot(simpson*t[1]/3, y, 1), C.transform("full", 0.5 + 4j, 1.0), rtol=1e-6)
