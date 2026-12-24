"""The Hamiltonian of two deuterons with a fixed angular momentum is compared with the exact evolution in the Fock basis."""
import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.basis import Params
from rlm3d.dd_propagation import DeuteronPairs, pair_source
from rlm3d.exact4b import TwoDeuterons, sixj


def setup(n_r, l_max, omega):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=omega, c_s=0, c_t=0, n_nucleons=4)
    c = np.array([-900.0, -1500.0, -1100.0])[:n_r]*np.array([1.0, 1.3, 0.8])[:l_max + 1, None]
    return p, c


def wave(k=0.2, b=4.0):
    def F(x, y, z):
        return np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b**2))*np.sinc(k*np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0))/np.pi)
    return F


def moments(apply, x, y, n):
    out = []
    for _ in range(n):
        out.append(y @ x)
        x = apply(x)/100
    return np.array(out)


def test_sixj_orthogonality():
    s = np.array([[(2*x + 1)*sixj(2, 3, x, 4, 3, f)*sixj(2, 3, x, 4, 3, 2) for x in range(1, 6)] for f in range(1, 6)])
    assert np.allclose(s.sum(1)*5, np.eye(5)[1], atol=1e-12)


@pytest.mark.parametrize("n_r, l_max, omega", [(2, 1, 0.0), (2, 1, 4.0), (3, 1, 4.0), (2, 2, 4.0)])
def test_moments_agree_with_the_fock_basis(n_r, l_max, omega):
    p, c = setup(n_r, l_max, omega)
    T = TwoDeuterons(p, c)
    v = T.source(T.multipoles(wave()))
    for disconnected in (False, True):
        if disconnected and l_max == 2:
            continue
        B = DeuteronPairs(p, c, pair_source(p, c), disconnected)
        H = B.hamiltonian()
        x = T.project(v, not disconnected)
        a = moments(lambda q: T.apply(q, disconnected), x, v, 7)
        b = moments(lambda q: H @ q, B.source, B.source, 7)
        assert np.allclose(a/a[0], b/b[0], rtol=1e-10)
        # the projector of the antisymmetric states is one half of 1 - P_12 for a symmetric source
        if disconnected:
            assert first[1]/b[0] == pytest.approx(2*first[0]/a[0], rel=1e-10)
        first = a[0], b[0]


def test_hamiltonian_is_symmetric_and_the_correlator_agrees():
    p, c = setup(3, 1, 4.0)
    T, rng = TwoDeuterons(p, c), np.random.default_rng(0)
    for disconnected in (False, True):
        x, y = (T.project(rng.normal(size=T.dim), not disconnected) for _ in range(2))
        assert np.allclose(T.project(x, not disconnected), x)
        assert y @ T.apply(x, disconnected) == pytest.approx(x @ T.apply(y, disconnected), rel=1e-11)
    from rlm3d.nd_estimator import lanczos
    v = T.source(T.multipoles(wave()))
    norm, alpha, beta, overlap = lanczos(T.apply, T.project(v), v[None], 60)
    e, u = np.linalg.eigh(np.diag(alpha) + np.diag(beta[:-1], 1) + np.diag(beta[:-1], -1))
    G = norm*(overlap[:, 0] @ u) @ (np.exp(-1j*e*0.2)*u[0])
    B = DeuteronPairs(p, c, pair_source(p, c))
    exact = B.source @ expm_multiply(-0.2j*B.hamiltonian(), B.source.astype(complex))
    assert G/(v @ T.project(v)) == pytest.approx(exact/(B.source @ B.source), abs=1e-9)
