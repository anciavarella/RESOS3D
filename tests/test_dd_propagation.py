"""Tests of the propagation of four annihilation operators for two deuterons (dd_propagation.py)."""
from dataclasses import replace

import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.dd_integral import Kernel, solve_time
from rlm3d.dd_propagation import DeuteronPairs, pair_source, separate_pairs
from rlm3d.factorized import FourNucleons
from scipy.sparse.linalg import expm_multiply

C_R = np.array([-900.0, -1500.0, -1100.0])


def setup(n_r=3, omega=0.0, l_max=1):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=omega, c_s=0, c_t=0, n_nucleons=4)
    return p, np.tile(C_R[:n_r], (l_max + 1, 1))


def test_source_agrees_with_the_quadrature():
    p, c = setup()
    x = FourNucleons(p, c[0]).source(0.2, 4.0)
    S = pair_source(p, c)
    d, n = 4, np.arange(3)
    y = np.moveaxis(x.reshape((3, d)*4)[n[:, None], :, n[:, None], :, n, :, n, :], (0, 1), (0, 3))
    assert np.allclose(S, y, atol=1e-10)


@pytest.mark.parametrize("omega", [0.0, 4.0])
def test_exact_correlators_agree_with_all_amplitudes(omega):
    p, c = setup(2, omega)
    Q = FourNucleons(p, c[0])
    x, S, t = Q.source(0.2, 4.0), pair_source(p, c), 0.13
    y = Q.evolve(x.astype(complex), (0, 1, 2, 3), t)
    A = DeuteronPairs(p, c, S)
    assert A.source @ expm_multiply(-1j*t*A.hamiltonian(), A.source.astype(complex)) == pytest.approx(np.sum(4*Q.antisymmetrize(x)*y), abs=1e-9)
    if omega == 0:
        disc = 2*np.sum(x*Q.evolve(Q.evolve(x.astype(complex), (0, 1), t), (2, 3), t))
        D = DeuteronPairs(p, c, S, True)
        assert D.source @ expm_multiply(-1j*t*D.hamiltonian(), D.source.astype(complex)) == pytest.approx(disc, abs=1e-9)
        assert separate_pairs(p, c, S, t, 1, exact=True)[1] == pytest.approx(disc, abs=1e-9)


def test_trotter_error_is_quadratic_and_the_pairs_factorize():
    p, c = setup()
    c = c*np.array([[1.0], [1.3]])                  # a coupling that depends on L
    S, T = pair_source(p, c), 0.2
    A, D = DeuteronPairs(p, c, S), DeuteronPairs(p, c, S, True)
    exact = A.source @ expm_multiply(-1j*T*A.hamiltonian(), A.source.astype(complex))
    err = []
    for n in (20, 40):
        err.append(abs(A.correlator(A.step(T/n), n)[0][-1] - exact))
        assert np.allclose(D.correlator(D.step(T/n), n)[0], separate_pairs(p, c, S, T/n, n), atol=1e-11)
    assert err[0]/err[1] == pytest.approx(4, rel=0.1)


def test_agreement_with_the_integral_equation():
    p, c = setup()
    T, S = 0.2, pair_source(p, c)
    A = DeuteronPairs(p, c, S)
    exact = A.source @ expm_multiply(-1j*T*A.hamiltonian(), A.source.astype(complex))/(A.source @ A.source)
    K = Kernel(replace(p, n_nucleons=3), c[0])
    f = K.source(0.2, 4.0)
    out = [solve_time(K, [f], T/n, n)[:, 0, 0] for n in (80, 160)]
    out = [x[-1]/x[0] for x in out]
    assert (4*out[1] - out[0])/3 == pytest.approx(exact, abs=1e-4)


@pytest.mark.parametrize("cut", ["rotation", "step"])
def test_truncation(cut):
    p, c = setup()
    A = DeuteronPairs(p, c, pair_source(p, c))
    step = A.step(0.01)
    full, rows, weight = A.correlator(step, 20, 0.0, cut)
    assert weight == 0
    err, kept = [], []
    for delta in (1e-2, 1e-3, 1e-5):
        x, n, w = A.correlator(step, 20, delta, cut)
        err.append(np.abs(x - full).max()/full[0].real)
        kept.append(n.max())
        assert w > 0
    assert err[2] < 1e-3 and err[2] < err[1] < err[0]
    assert kept[0] < kept[1] < kept[2] <= rows.max()
