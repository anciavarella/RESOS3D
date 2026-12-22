"""Correlators from the spectrum, the center-of-mass factor, and the one-nucleon correlator."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.basis import HBARC, Params
from rlm3d.estimator import cm_factor, fourier
from rlm3d.exact2b import RelativeBasis, evolve
from rlm3d.prop_numba import NucleonBasis
from rlm3d.sources import cm_width
from rlm3d.spectral import Spectrum, one_nucleon

P = Params(a=2.0, n_r=6, l_max=2, omega=4.0, c_s=0, c_t=0)


def test_correlator_and_transforms():
    R = RelativeBasis(P)
    c = np.linspace(-300.0, -500.0, P.n_r)
    H, v, u = R.hamiltonian(c), R.vector(weight=c), R.vector("1s", weight=c)
    S = Spectrum(H)
    w = S.weights(v, u)
    times = np.linspace(0, 1, 4001)
    ref = evolve(H, v, u, 1.0, 4000)[:, 0]
    assert np.abs(S.correlator(w, times) - ref).max() < 1e-9*abs(ref).max()
    E, eps = np.array([3.0, 9.0]), 4.0
    G = fourier(times, ref, E, eps, 6.0)
    assert np.allclose([S.transform(w, e, eps, 6.0, 1.0) for e in E], G, rtol=1e-6)
    z = np.array([v @ np.linalg.solve((e + 6.0 + 1j*eps)*np.eye(R.dim) - H.toarray(), u) for e in E])
    assert np.allclose([S.transform(w, e, eps, 6.0) for e in E], z, rtol=1e-9)
    b = 3.0
    D = fourier(times, ref/cm_factor(times, b), E, eps)
    assert np.allclose(S.transform_divided(w, E, eps, 1.0, lambda t: cm_factor(t, b)), D, rtol=1e-6)


def test_one_nucleon():
    """The Hamiltonian is that of the many-body code for A = 1, and the energy converges to 3 omega/2."""
    p = replace(P, n_nucleons=1, a=1.0, n_r=20)
    H, v = one_nucleon(p)
    B = NucleonBasis(p, (0,))
    h = B.hamiltonian().toarray()
    keep = [k for k, s in enumerate(B.states) if s[0] % p.modes_per_radius == 0]
    assert np.abs(h[np.ix_(keep, keep)] - H).max() < 1e-10
    err = []
    for a in (2.0, 1.0, 0.5):
        S = Spectrum(one_nucleon(replace(p, a=a, n_r=round(24/a)))[0])
        err.append(6.0 - S.energies[0])
    assert err[0]/err[1] == pytest.approx(4, rel=0.05) and err[1]/err[2] == pytest.approx(4, rel=0.05)
    assert Spectrum(H).weights(v)[0] > 0.999


def test_center_of_mass_factor_without_penalty():
    """For noninteracting nucleons at omega = 0 the correlator is the product of the factor of the
    center of mass and the free relative propagator at zero distance.

    The comparison is made at the imaginary time t = -i tau, where the states at the energies of the
    lattice cutoff do not contribute.
    """
    tau, err = np.array([0.15, 0.2, 0.25]), []
    for a in (1.5, 1.0):
        p = replace(P, a=a, n_r=round(18/a), l_max=16)
        b = cm_width(p)
        R = RelativeBasis(replace(p, omega=0.0))
        v = R.vector(b=b)
        x = [v @ expm_multiply(-t*R.H0, v, traceA=0) for t in tau]
        exact = (p.m_n/(4*np.pi*HBARC**2*tau))**1.5
        factor = cm_factor(-1j*tau, b)
        assert np.abs(factor.imag).max() < 1e-14 and factor.real.max() < 0.8
        err.append(np.abs(x/factor.real/exact - 1))
    assert err[1].max() < 0.06
    assert np.allclose(err[0]/err[1], 1.5**2, rtol=0.15)     # the error is of order a^2
