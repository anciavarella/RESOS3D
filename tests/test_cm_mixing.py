"""The channels with excited states of the center of mass (rlm3d/cm_mixing.py)."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.cm_mixing import CHANNELS, Mixing, born, vectors
from rlm3d.exact_ope import CoupledBasis
from rlm3d.ope_estimator import OpeReference


def params(a, n_r, l_max):
    return Params(a=a, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0, r_0=1.2)


@pytest.mark.parametrize("name,l_max,tol", [("1S0", 10, 1e-3), ("3S1", 8, 6e-3)])
def test_first_order(name, l_max, tol):
    """The first-order amplitudes are diagonal in the state of the center of mass, as in the continuum."""
    B, k = CoupledBasis(params(0.75, 28, l_max), name), np.array([0.3])
    free, v = (np.concatenate([vectors(B, k, *c, potential=x) for c in CHANNELS[name]], axis=1)
               for x in (False, True))
    x = born(name, k, 1.2)
    assert np.abs(free.T @ v - x).max() < tol*np.abs(x).max()


@pytest.mark.parametrize("name", list(CHANNELS))
def test_mixing(name):
    """The 0s part is that of the estimator without mixing, and the elements for 0s approach the continuum."""
    R = OpeReference(params(1.0, 20, 6), name, tuning="forward")
    M = Mixing(R)
    n = len(R.continuum.waves)
    assert np.abs(M.sources[:, :4*n] - R.vectors[:, 1:]
                  - np.outer(R.vectors[:, 0], np.arange(4*n) < 4)).max() < 1e-10
    z = 10 + 4j
    T, _ = M.amplitude(z)
    assert np.allclose(T, T.T, rtol=1e-6, atol=1e-6*np.abs(T).max())
    assert np.allclose(T[:n, :n], R.amplitude(z), rtol=1e-5, atol=1e-5*np.abs(T).max())
    single, coupled, _ = (abs((x - R.continuum.p_cot_delta(z))[0, 0]) for x in M.p_k_inverse(z))
    if name == "3S1":
        assert coupled < 0.5*single
