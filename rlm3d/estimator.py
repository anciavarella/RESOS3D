"""Estimator of the scattering amplitude and of the phase shift (Section V of the note).

Couplings and amplitudes are in MeV fm^3, energies are in MeV, times are in MeV^-1, and momenta and
p cot(delta) are in fm^-1.
"""
import numpy as np

from .basis import HBARC, M_N


def fourier(times, corr, energies, eps, shift=0.0):
    """G(E) = -i int_0^T dt exp(i (E + shift + i eps) t) C(t) with Simpson's rule (Eq. correlator).

    The times are uniform, and the number of intervals is even. The shift is the center-of-mass
    energy 3 omega/2.
    """
    n = len(times) - 1
    dt = times[1] - times[0]
    if n % 2 or not np.allclose(np.diff(times), dt):
        raise ValueError("an even number of equal intervals is required")
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4, 2
    z = np.asarray(energies, float) + shift + 1j*eps
    return -1j*np.exp(1j*np.outer(z, times)) @ (w*dt/3*corr)


def amplitude(G, c_ch):
    """T(E) = C_ch + C_ch^2 G(E) (Eq. estimator)."""
    return c_ch + c_ch**2*np.asarray(G)


def inverse_from_bubble(I, c_ch):
    """T^-1 = 1/C_ch - I(E), with I(E) the function G(E) at C_ch = 0."""
    return 1/c_ch - np.asarray(I)


def momentum(E, m_n=M_N):
    """p = sqrt(m_N E) in fm^-1. The energy may be complex."""
    return np.sqrt(m_n*np.asarray(E, complex))/HBARC


def _scale(m_n):
    """4 pi/m_N in the units MeV fm^2 of 1/(T^-1 fm)."""
    return 4*np.pi*HBARC**2/m_n


def p_cot_delta(T_inv, m_n=M_N):
    """-(4 pi/m_N) Re T^-1 in fm^-1 (Eq. estimator).

    At finite eps this contains a shift, and it is kept for comparison with p_cot_delta_complex.
    """
    return -_scale(m_n)*np.real(T_inv)


def unitarity_ratio(T_inv, E, m_n=M_N):
    """Im T^-1 divided by m_N p/(4 pi). The value is one for an exact amplitude at eps = 0."""
    return _scale(m_n)*np.imag(T_inv)/momentum(E, m_n).real


def p_cot_delta_complex(T_inv, E, eps, m_n=M_N):
    """-(4 pi/m_N) T^-1 + i p at the complex energy E + i eps, in fm^-1. The real part is the settled
    estimator of p cot(delta).

    The amplitude is analytic in the upper half plane. Therefore, for an exact amplitude this is the
    function p cot(delta) at E + i eps, which is real for a constant p cot(delta). The real part does
    not contain the shift Im sqrt(m_N (E + i eps)) of p_cot_delta, and the imaginary part measures
    the violation of unitarity.
    """
    return -_scale(m_n)*np.asarray(T_inv) + 1j*momentum(np.asarray(E) + 1j*eps, m_n)


def cm_factor(t, b, m_n=M_N):
    """<phi_0s| exp(-i P^2 t/(2M)) |phi_0s> = (1 + i t/(2 M b^2))^(-3/2) for a free center of mass.

    Here phi_0s is proportional to exp(-R^2/(2 b^2)) and M = 2 m_N. The momentum distribution is
    proportional to exp(-P^2 b^2), which gives the factor 2 in front of M b^2.
    """
    return (1 + 1j*np.asarray(t)*HBARC**2/(4*m_n*b**2))**(-1.5)
