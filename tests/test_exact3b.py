"""The reference for three nucleons against the Hamiltonian of the fast engine and the continuum."""
from dataclasses import replace

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.special import sph_harm_y

from rlm3d.angular import orbitals
from rlm3d.basis import HBARC, Params
from rlm3d.exact3b import SWAP_12, SWAP_23, ThreeNucleons
from rlm3d.prop_numba import NucleonBasis
from rlm3d.pair_coupling import doublet, free_profile
from rlm3d.three_body_continuum import E_TRITON, ThreeBody
from rlm3d.tuning import three_nucleon_couplings

BASE = dict(a=1.3, omega=5.0, n_nucleons=3)


def three_body_term(B, d_3):
    """H_3 = sum over the components of int d^3r D(r) (psi^dag)^3 psi^3 in the modes n up, n down, and p up."""
    p = B.p
    L, m = np.array(orbitals(p.l_max)).T
    s = B.states.astype(int)
    r, kind, orb = s//(4*len(L)), s % 4, (s//4) % len(L)
    order = np.argsort(kind, axis=1)
    k = np.take_along_axis(kind, order, axis=1)
    i = np.flatnonzero((r[:, 0] == r[:, 2]) & (r[:, 0] == r[:, 1]) & (np.diff(k, axis=1) > 0).all(axis=1))
    x, w = np.polynomial.legendre.leggauss(3*p.l_max + 2)
    Y = np.array([sph_harm_y(a, b, np.arccos(x), 0.0).real for a, b in zip(L, m)])
    sign = np.array([np.linalg.det(np.eye(3)[q]) for q in order[i]])
    v = sign[:, None]*np.prod([Y[orb[i, q]] for q in range(3)], axis=0)*np.sqrt(2*np.pi*w)
    R = p.a*(r[i, 0] + 1)
    v = v*np.sqrt(np.asarray(d_3)[r[i, 0]])[:, None]/(p.a*R[:, None]**2)
    V = sp.csr_matrix((v.ravel(), (np.repeat(i, len(x)), (r[i, :1]*len(x) + np.arange(len(x))).ravel())),
                      shape=(B.dim, p.n_r*len(x)))
    return (V @ V.T).toarray()


@pytest.mark.parametrize("channel", ["doublet", "quartet"])
@pytest.mark.parametrize("l_max,n_r", [(1, 3), (2, 2)])
def test_spectrum(channel, l_max, n_r):
    """All levels of the reference are levels of the full sector, with couplings that depend on the radius."""
    c = np.array([-200.0, -260.0, -300.0])[:n_r], np.array([-15.0, 10.0, 20.0])[:n_r]
    p = Params(n_r=n_r, l_max=l_max, c_s=tuple(c[0]), c_t=tuple(c[1]), **BASE)
    d_3 = np.array([900.0, 400.0, 1500.0])[:n_r]
    T = ThreeNucleons(p, channel, d_3)
    eye = np.eye(T.dim)
    P = np.array([T.antisymmetrize(v) for v in eye])
    H = np.array([T.apply(v) for v in eye])
    assert np.abs(H - H.T).max() < 1e-10*np.abs(H).max()
    assert np.abs(P @ P - P).max() < 1e-13 and np.abs(P @ H - H @ P).max() < 1e-10*np.abs(H).max()
    e, u = la.eigh(P)
    u = u[:, e > 0.5]
    levels = la.eigvalsh(u.T @ H @ u)
    # three modes with l = 0. The second neutron with spin up is at the second radius
    s = NucleonBasis(p, (0, 1, 2 if channel == "doublet" else p.modes_per_radius))
    full = s.hamiltonian().toarray()
    if channel == "doublet":
        full = full + three_body_term(s, d_3)
    exact = la.eigvalsh(full)
    assert np.allclose(T.lowest(k=4)[0] + 1.5*p.omega, levels[:4], atol=1e-5)
    near = np.abs(exact[None] - levels[:, None]).min(axis=1)
    assert near.max() < 1e-9*np.abs(exact).max()
    if channel == "doublet":        # the lowest level has total angular momentum zero
        assert abs(levels[0] - exact[0]) < 1e-9*np.abs(exact).max()


def test_continuum():
    """The ratio 1.179, the factor 22.7, and the independence from the cutoff."""
    q = ThreeBody("quartet")
    assert abs(q.scattering_length()*q.gamma - 1.17907) < 2e-5
    assert abs(q.k_cot_delta(1.5).imag) < 1e-10
    u = ThreeBody("doublet", 1e3, H=0.0, gamma_t=1e-5, a_s=1e6, n=240)
    e = np.array(u.levels(-1e7))
    assert np.allclose(np.sqrt(e[-2]/e[-3]), 22.694, rtol=3e-3)
    a = [ThreeBody("doublet", c, n=120) for c in (4.0, 20.0)]
    assert all(abs(x.levels(-20)[-1] + 8.482) < 1e-6 for x in a)
    assert abs(a[0].scattering_length() - a[1].scattering_length()) < 0.02


def test_continuum_wavefunction():
    """The wavefunction of the radius changes sign if two nucleons are exchanged."""
    T = ThreeBody("doublet", 20.0, H=0.0, n=60)
    f = np.array([np.exp(-T.q), 0.3/(1 + T.q**2)])
    psi = T._wavefunction(f, 0.2)
    p1, p2 = np.array([0.3, -0.5]), np.array([0.7, 0.2])
    p3 = -p1 - p2

    def value(a, b, c):
        p = (a - b)/2
        return psi(p[0], p[1], c[1], c[0])
    x = value(p1, p2, p3)
    assert np.allclose(np.kron(SWAP_12, SWAP_12) @ value(p2, p1, p3), -x, atol=1e-13)
    assert np.allclose(np.kron(SWAP_23, SWAP_23) @ value(p1, p3, p2), -x, atol=1e-13)


def test_limit_cycle():
    """The three-body coupling changes sign as a function of the cutoff, in the continuum and at the first radius."""
    assert ThreeBody("doublet", 8.0, n=100).H < 0 < ThreeBody("doublet", 11.0, n=100).H
    d = {}
    for l_max in (6, 18):
        T = ThreeNucleons(three_nucleon_couplings(Params(a=1.0, n_r=2, l_max=l_max, omega=4.0, c_s=0, c_t=0,
                                                         n_nucleons=3)), "doublet")
        d[l_max] = T.tune_profile(-8.482, positive=False)[0][0]
    assert d[6] > 0 > d[18]
    with pytest.raises(ValueError):
        T.tune_profile(-8.482)


def test_center_of_mass():
    """The expectation value of R^2 follows from the derivative of the Hamiltonian with respect to omega^2."""
    p = Params(n_r=4, l_max=2, c_s=-300.0, c_t=-10.0, **BASE)
    T = ThreeNucleons(p, "doublet", 500.0)
    x = T.start()
    h = [x @ ThreeNucleons(Params(n_r=4, l_max=2, c_s=-300.0, c_t=-10.0, a=1.3, omega=w, n_nucleons=3),
                           "doublet", 500.0).apply(x) for w in (5.0, 6.0)]
    assert np.isclose(T.center_of_mass(x)[0], (h[1] - h[0])/(1.5*p.m_n/HBARC**2*11.0), rtol=1e-10)


def test_continuum_radius():
    """In the unitary limit m |E| <r^2> = (1 + s_0^2)/9 with s_0 = 1.00624 for a level far below the cutoff."""
    T = ThreeBody("doublet", 300.0, H=0.0, gamma_t=1e-6, a_s=1e7, n=160)
    e = [x for x in T.levels(-1e6) if -1e4 < x < -1][0]
    r = T.radius(e, n_p=160, n_x=32)
    assert np.isclose(r*np.sqrt(-T.scale*e), np.sqrt((1 + 1.00624**2)/9), rtol=6e-3)


def test_three_body_tuning():
    """Both forms of the coupling give the energy, and the profile satisfies its condition for the 0s state."""
    p = three_nucleon_couplings(Params(a=2.0, n_r=4, l_max=6, omega=4.0, c_s=0, c_t=0, n_nucleons=3))
    T = ThreeNucleons(p, "doublet")
    d, e, _ = T.tune_constant(-8.482, guess=300.0)
    assert d > 0 and abs(e - T.lowest()[0][0]) < 1e-3 and abs(e + 8.482) < 1e-3
    T.tune_profile(-8.482, floor=1e-3, positive=False)
    # the state x = (E - H_0)^-1 |0s> of the condition is an eigenstate of the Hamiltonian with D(r)
    e = T.lowest(k=3)[0]
    assert np.abs(e + 8.482).min() < 1e-2
    _, _, scale = T.tune_profile(-8.482)
    assert abs(T.lowest()[0][0] + 8.482) < 1e-3 and T.d_3.min() > 0 and 0.5 < scale < 2


def test_weight_of_the_point_state():
    """D(r) times three nucleons at one point gives the wavefunction divided by r, which is the weight in the tuning."""
    p = Params(a=0.8, n_r=6, l_max=0, omega=0.0, c_s=0, c_t=0, n_nucleons=3)
    T = ThreeNucleons(p, "doublet", 1.0)
    f = T.r**2*np.exp(-T.r**2/8)*np.sqrt(p.a)/T.r       # int r^2 dr of the mode 1/(r sqrt(a)) and a Gaussian
    X = np.einsum("i,j,k,ts->ijkts", f, f, f, T.point)
    out = (T.apply(X.ravel()) - ThreeNucleons(p, "doublet").apply(X.ravel()))
    weight = T.at_point(out)/np.sum(T.point**2)
    psi = np.exp(-3*T.r**2/8)
    assert np.allclose(weight*T.r/psi, weight[0]*T.r[0]/psi[0], rtol=1e-12)


def test_free_profile():
    """Without the penalty and with the same wall the triton is at its energy, and with the penalty the 0s state is found."""
    p = Params(a=1.0, n_r=4, l_max=8, omega=0.0, c_s=0.0, c_t=0.0, n_nucleons=3)
    D = free_profile(p, 2.0, E_TRITON, extra=0.0)
    e, _ = doublet(p, 2.0, D).lowest(tol=1e-8)
    assert np.isclose(e[0], E_TRITON, atol=1e-3)
    T = doublet(replace(p, omega=8.0), 2.0)
    scale, x = T.scale_profile(free_profile(p, 2.0, E_TRITON), E_TRITON)
    # the center of mass is not separated at this size, so the ratio is only required to be of order one
    assert 0.8 < scale < 1.3 and 0.6 < T.observables(x)[0] < 1.3
