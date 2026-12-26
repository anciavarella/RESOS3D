"""RESOS estimator for two deuterons on the cubic lattice (rlm3d/dd_cubic.py)."""
import numpy as np
import pytest

from rlm3d.cubic import CubicParams, lattice_params, loop
from rlm3d.dd_cubic import DeuteronPair, PairAmplitude, coupling_for_binding, deuteron_energy, deuteron_mass, inverse_length, pair_energies
from rlm3d.pair_cubic import TwoDeuterons


def test_normalization_with_two_nucleons():
    """For two distinguishable particles with zero momentum and a contact interaction the amplitude is 1/(1/C - I(z)). The norm 2 of two equal deuterons is introduced by a factor of the weights."""
    p = CubicParams(2.0, 3, -300.0, 0.0)
    e = pair_energies(p, (0, 0, 0)).ravel()
    E, u = np.linalg.eigh(np.diag(e) + p.c_s/p.a**3/p.n_sites)
    A = PairAmplitude.__new__(PairAmplitude)
    A.volume, A.energies, A.weights = (p.L*p.a)**3, E, 2*u[0]**2
    z = np.array([1j, 2 + 3j, -4])
    assert np.allclose(A.T(z), 1/(1/p.c_s - loop(p, z)), rtol=1e-9)
    # an exact amplitude of zero range gives the scattering length at every energy
    k = np.sqrt(1500.0*np.array(z, complex))/197.327
    assert np.allclose(inverse_length(4*np.pi*197.327**2/1500.0/(1/3.0 + 1j*k), z, 1500.0), 1/3.0)


def test_deuteron():
    p = lattice_params(3.0, 3)
    D = TwoDeuterons(p)
    for P in ((0, 0, 0), (0, 1, 1)):
        assert deuteron_energy(p, 2*np.pi*np.array(P)/3) == pytest.approx(D.energy[P], abs=1e-8)
    assert deuteron_energy(lattice_params(3.0, 2, a_3s1=coupling_for_binding(3.0, 2.2)), L=48) == pytest.approx(-2.2, abs=1e-6)
    ratio = [deuteron_mass(lattice_params(a, 2, a_3s1=5.42), L=32)/(2*p.m_n) for a in (4.0, 2.0)]
    assert ratio[0] > ratio[1] > 1


@pytest.mark.parametrize("a,L", [(3.0, 2), (4.0, 3)])
def test_correlator_and_amplitude(a, L):
    """The Lanczos coefficients against the exact correlator of pair_cubic.py, and the two forms of the amplitude."""
    p = lattice_params(a, L)
    D, X, t = TwoDeuterons(p), DeuteronPair(p), 0.05*np.arange(4)
    F = np.ones(D.N)
    A = PairAmplitude(p, X.E_d, *X.lanczos(100))
    c = A.correlator(t)
    assert np.abs(c/c[0]*np.exp(-2j*X.E_d*t) - D.exact(D.source(F), t, 20)).max() < 1e-5
    assert np.abs(2/c[0].real*np.exp(-2j*X.E_d*t) - D.disconnected(F, t)/D.norm(F, D.source(F))).max() < 1e-12
    v = X.source
    h = X.apply(v) - 2*X.E_d*v
    z = np.array([2j, 1 + 4j])
    second = np.sum(A.weights*A.energies**2/(z[:, None] - A.energies), axis=1)
    assert np.allclose(A.T(z), A.volume/2*(np.vdot(v, h) + second), rtol=1e-8)
