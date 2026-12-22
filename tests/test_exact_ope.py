"""The exact reference with one pion exchange and the solution in the continuum."""
from dataclasses import replace

import numpy as np
import pytest
import scipy.linalg as la

from rlm3d.basis import HBARC, M_N, Params
from rlm3d.continuum import Continuum, phase_shifts
from rlm3d.exact2b import PairBasis, RelativeBasis
from rlm3d.exact_ope import CoupledBasis, Resolvent
from rlm3d.ope_estimator import OpeReference, interpolate, momentum_nodes
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.tuning import coupling_profile

P = Params(a=1.1, n_r=2, l_max=2, omega=4.0, c_s=(-350.0, -420.0), c_t=(-20.0, 15.0), r_0=1.0)


@pytest.mark.parametrize("l_max,n_r", [(1, 3), (2, 2)])
def test_against_all_two_nucleon_states(l_max, n_r):
    """The spectrum and the correlator agree with the Hamiltonian built from the fermion terms."""
    c = np.linspace(-350, -420, n_r)
    p = replace(P, l_max=l_max, n_r=n_r, c_s=tuple(c), c_t=tuple(0.1*c))
    B = PairBasis(p)
    H = B.hamiltonian().toarray()
    E, U = la.eigh(H)
    t = np.linspace(0, 0.3, 7)
    for name, ch in CHANNELS.items():
        C = CoupledBasis(p, name)
        g = ch.coupling(p)
        e, u = la.eigh(C.dense(g))
        near = np.abs(e[:, None] - E[None]).min(axis=1)
        assert near.max() < 1e-10*np.abs(E).max()       # every level is a level of the full Hamiltonian
        a, b = U.T @ B.vector(pair_source(p, ch)), u.T @ C.point_vector(
            RelativeBasis(p).source_profile())
        x, y = (np.exp(-1j*np.outer(t, k)) @ w**2 for k, w in ((E, a), (e, b)))
        assert np.abs(x - y).max() < 1e-11*x[0].real


def test_without_pion():
    p = replace(P, r_0=None, n_r=5, l_max=3, c_s=0, c_t=0)
    c = np.linspace(-300, -400, 5)
    C, R = CoupledBasis(p, "1S0"), RelativeBasis(p)
    assert np.allclose(la.eigvalsh(C.dense(c)), la.eigvalsh(R.hamiltonian(c).toarray()), rtol=1e-11)


@pytest.mark.parametrize("name", ["1S0", "3S1"])
def test_resolvent(name):
    p = replace(P, n_r=6, l_max=3, c_s=0, c_t=0)
    c = np.linspace(-150, -200, 6)
    B = CoupledBasis(p, name)
    v = np.concatenate([B.point_vector(c*0.1)[:, None], B.pion_vectors([0.2, 0.6])], axis=1)
    H = B.dense(c)
    sigma = la.eigvalsh(H)[0] - 3.0
    f = B.factor(sigma, c)
    assert np.allclose(B.solve(f, v), np.linalg.solve(H - sigma*np.eye(B.dim), v), rtol=1e-8, atol=1e-12)
    z = np.array([7 + 2j, 25 + 2j])
    G = Resolvent(B, v, sigma, factors=f, test=z)
    ref = [v.T @ np.linalg.solve(q*np.eye(B.dim) - H, v) for q in z]
    assert np.abs(np.array([G(q) for q in z]) - ref).max() < 1e-7*np.abs(ref).max()


def test_pion_vectors():
    """The norm of V_pi|phi> converges to the integral over the relative and center-of-mass positions."""
    p = replace(P, a=0.75, n_r=14, l_max=12, c_s=0, c_t=0)
    r, w = np.polynomial.legendre.leggauss(200)
    r, w = 10*(r + 1), 10*w
    from rlm3d.continuum import potential
    from scipy.special import spherical_jn
    for name, waves in (("1S0", (0,)), ("3S1", (0, 2))):
        V = potential(r, name, 1.0)
        f = np.array([np.sqrt(4*np.pi)*spherical_jn(L, 0.5*r)/0.5**L for L in waves])
        s = np.einsum('abr,br->abr', V, f)
        exact = np.einsum('r,abr,acr->bc', w*r**2, s, s)
        v = CoupledBasis(p, name).pion_vectors([0.5])
        assert np.allclose(v.T @ v, exact, rtol=0.05, atol=0.01*np.abs(exact).max())


def test_continuum_without_pion():
    for a_s in (-23.7, 5.42):
        c = Continuum("1S0", None, a_s)
        assert np.allclose(c.p_cot_delta(5 + 2j), -1/a_s, atol=1e-9)
        k = np.sqrt(5*M_N)/HBARC
        assert np.isclose(c.tau_inverse(-5.0), M_N/(4*np.pi*HBARC**2)*(1/a_s - k), rtol=1e-9)
    assert np.isclose(c.bound_state(), -(HBARC/5.42)**2/M_N, rtol=1e-6)


def test_continuum_with_pion():
    """Unitarity, symmetry, the scattering length, and the convergence of the finite elements."""
    for name, a_s in (("1S0", -23.7), ("3S1", 5.42)):
        c, d = Continuum(name, 1.2, a_s), Continuum(name, 1.2, a_s, order=22, r_max=36.0)
        T0 = c.amplitude(1e-9)[0, 0]
        assert np.isclose(T0, 4*np.pi*HBARC**2/M_N*a_s, rtol=1e-3)
        for E in (2.0, 15.0):
            x = c.p_cot_delta(E)
            assert np.abs(x.imag).max() < 1e-8*np.abs(x).max()
            assert np.allclose(x, x.T, rtol=1e-8)
            assert np.allclose(x, d.p_cot_delta(E), rtol=1e-6)
    # agreement with a contact interaction of small range, obtained with an independent integration
    assert np.allclose(phase_shifts(c.p_cot_delta(5.0), 5.0), [107.32, -0.626, 0.66], atol=0.01)


def test_interpolation_in_the_momentum():
    """In the continuum, four fixed momenta reproduce the amplitude at the momentum of the energy."""
    for name, a_s in (("1S0", -23.7), ("3S1", 5.42)):
        c, k = Continuum(name, 1.2, a_s), momentum_nodes(4)
        for z in (1 + 2j, 9 + 2j, 19 + 2j):
            T = interpolate(c.off_shell(z, k), k, complex(c.momentum(z)), c.waves)
            assert np.abs(T - c.amplitude(z)).max() < 2e-3*np.abs(c.amplitude(z)).max()


@pytest.mark.parametrize("tuning", ["tau", "forward"])
def test_estimators_and_tuning(tuning):
    """The tuning conditions hold, and without one pion exchange both estimators are the present one."""
    p = replace(P, a=1.0, n_r=12, l_max=6, c_s=0, c_t=0, r_0=1.2)
    for name in CHANNELS:
        R = OpeReference(p, name, tuning=tuning)
        c, B = R.continuum, R.basis
        H = B.dense(R.c)
        s = B.point_vector(R.c*R.phi)[:, None] + (B.pion_vectors([0.0])[:, [0]] if tuning == "forward"
                                                  else 0)
        T = R.contact + s[:, 0] @ np.linalg.solve((-5.0 + R.e_cm)*np.eye(B.dim) - H, s[:, 0])
        if tuning == "tau":
            target, rtol = 1/c.tau_inverse(-5.0).real, 0.02     # exact if phi_0s were not cut off
        else:
            T += c.born([0.0])[0, 0]
            target, rtol = c.off_shell(-5.0, [0.0])[0, 0].real, 1e-8
        assert np.isclose(T, target, rtol=rtol)
    R = OpeReference(replace(p, r_0=None), "1S0", tuning=tuning)
    old = RelativeBasis(p)
    assert np.allclose(R.c, coupling_profile(old, -23.7), rtol=1e-6 if tuning == "tau" else 0.1)
    assert np.isclose(R.amplitude(5 + 2j)[0, 0], R.amplitude(5 + 2j, "point")[0, 0], rtol=1e-9)
