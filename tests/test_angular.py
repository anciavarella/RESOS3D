"""Sections A, B, G, and the penalty of Section D of writeup/check_matrix_elements.py."""
import numpy as np
import pytest
from scipy.special import sph_harm_y

from rlm3d.angular import contact_angular, gaunt, gpair, legendre_pair, orbitals
from .helpers import sphere


def test_gaunt_against_quadrature():
    th, ph, w = sphere(16)
    Y = {(l, m): sph_harm_y(l, m, th, ph) for l in range(5) for m in range(-l, l + 1)}
    err = 0
    for l, m in orbitals(3):
        for lp, mp in orbitals(3):
            for k, q in orbitals(4):
                num = np.sum(w*np.conj(Y[l, m])*Y[k, q]*Y[lp, mp])
                err = max(err, abs(num - gaunt(l, m, k, q, lp, mp)))
    assert err < 1e-12


def test_pair_coefficient_is_gaunt_coefficient():
    for l, m in orbitals(2):
        for lp, mp in orbitals(2):
            for L, M in orbitals(4):
                assert gpair(l, m, lp, mp, L, M) == pytest.approx(gaunt(L, M, l, m, lp, mp), abs=1e-13)


def test_contact_integral_against_quadrature():
    th, ph, w = sphere(16)
    Y = np.array([sph_harm_y(l, m, th, ph) for l, m in orbitals(2)])
    pair = np.einsum('ax,bx->abx', Y, Y)
    num = np.einsum('abx,cdx,x->abcd', pair.conj(), pair, w, optimize=True)
    assert np.abs(num - contact_angular(2)).max() < 1e-12


def test_source_angular_integral():
    th, ph, w = sphere(16)
    for i, (l, m) in enumerate(orbitals(2)):
        for lp, mp in orbitals(2):
            num = np.sum(w*np.conj(sph_harm_y(l, m, th, ph)*sph_harm_y(lp, mp, th, ph)))
            assert abs(num - (-1)**m*(l == lp and m == -mp)) < 1e-12


@pytest.mark.parametrize("l_max", [0, 1, 2])
def test_contact_is_sum_of_multipoles(l_max):
    D = sum((2*lam + 1)/(4*np.pi)*legendre_pair(lam, l_max) for lam in range(2*l_max + 1))
    assert np.abs(D - contact_angular(l_max)).max() < 1e-13


@pytest.mark.parametrize("l_max", [1, 2])
def test_penalty_angular_part_against_quadrature(l_max):
    th, ph, w = sphere(12)
    n = np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
    Y = np.array([sph_harm_y(l, m, th, ph) for l, m in orbitals(l_max)])
    one = np.einsum('ax,cx,ix,x->iac', Y.conj(), Y, n, w, optimize=True)
    num = np.einsum('iac,ibd->abcd', one, one)
    assert np.abs(num - legendre_pair(1, l_max)).max() < 1e-13
