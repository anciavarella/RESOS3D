"""Section C and the one pion exchange parts of Sections D and E of the check script."""
import numpy as np
import pytest
from scipy.special import sph_harm_y

from rlm3d.angular import cg, orbitals
from rlm3d import ope
from rlm3d.majorana import expand
from .helpers import SX, SY, SZ, sphere, symmetry_errors


def _angles(v):
    r = np.linalg.norm(v)
    return r, np.arccos(v[2]/r), np.arctan2(v[1], v[0])


def test_tensor_operator_and_solid_harmonic():
    rng = np.random.default_rng(1)
    for _ in range(20):
        v1, v2 = rng.normal(size=3), rng.normal(size=3)
        r, t, p = _angles(v1 - v2)
        n = (v1 - v2)/r
        sn = n[0]*SX + n[1]*SY + n[2]*SZ
        S12 = 3*np.kron(sn, sn) - ope.S1S2
        rhs = np.sqrt(24*np.pi/5)*sum((-1)**q*sph_harm_y(2, q, t, p)*ope.sigma_rank2(-q)
                                      for q in range(-2, 3))
        assert np.abs(S12 - rhs).max() < 1e-12
        r1, t1, p1 = _angles(v1)
        r2, t2, p2 = _angles(v2)
        for q in range(-2, 3):
            bip = sum(cg(1, mu, 1, nu, 2, q)*sph_harm_y(1, mu, t1, p1)*sph_harm_y(1, nu, t2, p2)
                      for mu in (-1, 0, 1) for nu in (-1, 0, 1))
            rhs = (r1**2*sph_harm_y(2, q, t1, p1) + r2**2*sph_harm_y(2, q, t2, p2)
                   - np.sqrt(40*np.pi/3)*r1*r2*bip)
            assert abs(r**2*sph_harm_y(2, q, t, p) - rhs) < 1e-12


def test_ope_matrix_elements_against_quadrature():
    r1, r2 = 1.0, 1.5
    central, tensor = ope.spatial(1, r1, r2, 1.0)
    th, ph, w = sphere(24)
    n = np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], 1)
    D = r1*n[:, None, :] - r2*n[None, :, :]
    R = np.linalg.norm(D, axis=2)
    TH, PH = np.arccos(D[:, :, 2]/R), np.arctan2(D[:, :, 1], D[:, :, 0])
    Y = np.array([sph_harm_y(l, m, th, ph) for l, m in orbitals(1)])
    rho = np.einsum('ax,cx,x->acx', Y.conj(), Y, w)

    def quad(F):
        return np.einsum('acx,xy,bdy->abcd', rho, F, rho, optimize=True)

    assert np.abs(quad(ope.w_y(R, 1.0)) - central).max() < 1e-8
    for q in range(-2, 3):
        assert np.abs(quad(ope.w_t(R, 1.0)*sph_harm_y(2, q, TH, PH)) - tensor[q]).max() < 1e-8


@pytest.mark.parametrize("l_max,same,different", [(0, 6, 96), (1, 1760, 9248)])
def test_ope_symmetry_and_counts(l_max, same, different):
    for r2, count in ((1.0, same), (1.5, different)):
        V = ope.ope_matrix(l_max, 1.0, r2, 1.0)
        assert max(symmetry_errors(V, l_max)) < 1e-10
        out, d = {}, V.shape[0]
        for a, b, c, e in np.argwhere(np.abs(V) > 1e-12).tolist():
            if r2 == 1.0:
                expand(0.5*V[a, b, c, e], [a, b], [e, c], out)
            else:
                expand(V[a, b, c, e], [a, d + b], [d + e, c], out)
        assert sum(len(k) == 4 and abs(v) > 1e-12 for k, v in out.items()) == count
