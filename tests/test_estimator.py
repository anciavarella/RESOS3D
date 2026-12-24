"""The estimator, the tuning, and the results files."""
import numpy as np
import pytest

from rlm3d.basis import HBARC, M_N, Params
from rlm3d.estimator import (amplitude, conformal_variable, fit_effective_range, fit_real_coefficients, fourier, inverse_from_bubble, momentum, p_cot_delta,
                             p_cot_delta_complex, unitarity_ratio)
from rlm3d.exact2b import PairBasis, RelativeBasis, evolve
from rlm3d.io import ResultsFile, data_name, save_new
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.three_body_continuum import ThreeBody
from rlm3d.tuning import (E_TUNE, SCATTERING_LENGTH, amplitude_from_correlator, channel_amplitude,
                          coupling_profile, target_inverse, tune_constant, wigner_couplings)


def basis(l_max=2, n_r=10, a=1.0, omega=4.0):
    return RelativeBasis(Params(a=a, n_r=n_r, l_max=l_max, omega=omega, c_s=0, c_t=0))


def test_formulas_for_an_exact_amplitude():
    a_s, E, eps = 5.42, np.array([2.0, 10.0]), 1.5
    k = M_N/(4*np.pi*HBARC**2)
    T_inv = k*(1/a_s + 1j*momentum(E))
    assert np.allclose(p_cot_delta(T_inv), -1/a_s)
    assert np.allclose(unitarity_ratio(T_inv, E), 1)
    assert np.allclose(p_cot_delta_complex(k*(1/a_s + 1j*momentum(E + 1j*eps)), E, eps), -1/a_s)
    # continuity of the target below threshold, where i p = -sqrt(-m_N E)
    assert target_inverse(-3.0, a_s, M_N) == pytest.approx(k*(1/a_s + 1j*momentum(-3.0 + 0j)))


def test_bubble_form_for_one_level():
    """For G = I/(1 - C I) the two forms of the estimator are equal."""
    I, C = 0.003 - 0.001j, -200.0
    assert 1/amplitude(I/(1 - C*I), C) == pytest.approx(inverse_from_bubble(I, C))


def test_fourier_transform_against_resolvent():
    R = basis(l_max=1, n_r=8)
    C, eps, shift = -300.0, 8.0, 6.0
    v, phi = R.vector(), R.source_profile()
    t = np.linspace(0, 3.0, 3001)
    corr = evolve(R.hamiltonian(C), v, v, 3.0, 3000)[:, 0]
    G = fourier(t, corr, [5.0, 10.0], eps, shift)
    exact = [phi @ R.dress(R.free_resolvent(e + shift + 1j*eps), C) @ phi for e in (5.0, 10.0)]
    assert np.allclose(G, exact, rtol=1e-5)
    with pytest.raises(ValueError):
        fourier(t[:-1], corr[:-1], [5.0], eps)


@pytest.mark.parametrize("a_s", [5.42, -23.7])
def test_tuning_reproduces_the_target(a_s):
    R, E_t = basis(), -5.0
    phi, phi1 = R.source_profile(), R.source_profile("1s")
    g0 = R.free_resolvent(E_t + 6.0)
    target = target_inverse(E_t, a_s, M_N)
    c, n = tune_constant(R, a_s, E_t)
    assert c < 0 and n >= 1
    assert 1/amplitude(phi @ R.dress(g0, c) @ phi, c) == pytest.approx(target, rel=1e-6)
    prof = coupling_profile(R, a_s, E_t, floor=0.0)
    g = R.dress(g0, prof)
    # the source has unit norm on the lattice up to the discretization error, which cancels here
    norm = np.sum(phi**2/R.strength)
    assert channel_amplitude(R, g, prof, phi, phi)/norm == pytest.approx(1/target, rel=1e-8)
    overlap = np.sum(phi1*phi/R.strength)/norm
    mixed = channel_amplitude(R, g, prof, phi1, phi)/channel_amplitude(R, g, prof, phi, phi)
    assert abs(mixed - overlap) < 1e-8


def test_profile_converges_to_the_target_with_l_max():
    """Away from the tuning energy the deviation from -1/a_s decreases with l_max."""
    E, eps, dev = 5.0, 2.0, []
    for l_max in (2, 6, 12):
        R = basis(l_max=l_max, n_r=20)
        phi = R.source_profile()
        prof = coupling_profile(R, 5.42)
        T = channel_amplitude(R, R.dress(R.free_resolvent(E + 6 + 1j*eps), prof), prof, phi, phi)
        dev.append(abs(p_cot_delta_complex(1/T, E, eps) + 1/5.42))
    assert dev[0] > dev[1] > dev[2] and dev[2] < 0.03


def test_files(tmp_path):
    p = Params(a=0.5, n_r=8, l_max=1, omega=4.0, c_s=0, c_t=0)
    assert data_name("corr", "1S0", p, 0.01, 2, "exact") == "corr_1S0_a0.5_l1_Nr8_om4_dt0.01_T2_exact.npz"
    save_new(tmp_path/"x.npz", c=np.arange(3))
    with pytest.raises(FileExistsError):
        save_new(tmp_path/"x.npz", c=np.arange(3))
    f = ResultsFile(tmp_path/"r.csv", ["a", "l"])
    f.append(dict(a=0.5, l=1, x=2.0))
    again = ResultsFile(tmp_path/"r.csv", ["a", "l"])
    assert again.has(dict(a=0.5, l=1)) and not again.has(dict(a=0.5, l=2))


@pytest.mark.parametrize("name", CHANNELS)
def test_radial_couplings_in_the_full_hamiltonian(name):
    """The Hamiltonian with C_S(r) and C_T(r) gives the tuned amplitude of the L = 0 basis."""
    p = wigner_couplings(Params(a=2.0, n_r=4, l_max=1, omega=4.0, c_s=0, c_t=0))
    ch, R = CHANNELS[name], RelativeBasis(p)
    c = ch.coupling(p)
    assert np.allclose(c, coupling_profile(R, SCATTERING_LENGTH[name]))
    assert np.ptp(c) > 100
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    v = B.vector(pair_source(p, ch, weight=c))
    H = B.hamiltonian()
    ref = evolve(R.hamiltonian(c), R.vector(weight=c), R.vector(weight=c), 0.2, 4)
    assert np.abs(evolve(H, v, v, 0.2, 4) - ref).max() < 1e-11*abs(ref[0, 0])
    z = E_TUNE + 1.5*p.omega
    G = v @ np.linalg.solve(z*np.eye(B.dim) - H.toarray(), v)
    phi = R.source_profile()
    T = amplitude_from_correlator(R, G, c, phi, phi)/np.sum(phi**2/R.strength)
    assert T == pytest.approx(1/target_inverse(E_TUNE, SCATTERING_LENGTH[name], M_N), rel=0.01)


def test_number_of_couplings_is_checked():
    with pytest.raises(ValueError):
        Params(a=1.0, n_r=3, l_max=0, omega=4.0, c_s=(1.0, 2.0), c_t=0)


def test_effective_range_fit_at_complex_energies():
    E, eps, a_s, r_e = np.array([0.0, 2.0, 5.0, 9.0]), 6.0, 5.42, 1.75
    p = momentum(E + 1j*eps)
    inverse = -(-1/a_s + r_e*p**2/2 - 1j*p)*M_N/(4*np.pi*HBARC**2)
    y = p_cot_delta_complex(inverse, E, eps)
    assert np.allclose(fit_effective_range(E + 1j*eps, y), [-1/a_s, r_e/2], atol=1e-12)
    both = fit_effective_range(E + 1j*eps, np.array([y, 2*y]), order=2, weights=[1, 2, 3, 4])
    assert np.allclose(both, [[-1/a_s, r_e/2, 0], [-2/a_s, r_e, 0]], atol=1e-10)


def test_conformal_variable():
    left, right = 0.74, 2.22
    assert np.allclose(conformal_variable([-left, 0, right], left, right), [-1, 0, 1])
    assert np.abs(conformal_variable(np.linspace(-9, 9, 7) + 4j, left, right)).max() < 1
    z = np.linspace(-1.5, 3.5, 11) + 1.0j                       # most of these are beyond the convergence of the powers of z
    w = conformal_variable(z, left, right)

    def error(x, n):                                            # function with both singularities
        A = x[:, None]**np.arange(n + 1)
        y = np.sqrt(left + z) + 0.3*np.sqrt(right - z)
        return abs(fit_real_coefficients(A, y)[0, 0] - np.sqrt(left) - 0.3*np.sqrt(right))
    assert error(w, 8) < 2e-2 and error(w, 8) < error(z, 8)/2


def test_continuum_neutron_deuteron_below_the_breakup():
    f = np.array([ThreeBody("quartet").amplitude(E) for E in (-0.5, 0.5, 1.5)])
    k = ThreeBody("quartet").momentum([-0.5, 0.5, 1.5])
    assert np.abs((1/f + 1j*k).imag).max() < 2e-3
