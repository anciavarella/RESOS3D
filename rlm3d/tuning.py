"""Tuning of the coupling of one channel with the estimator on the exact two-nucleon correlator.

The tuning is made at an energy E_t < 0 and eps = 0, below the threshold of the two nucleons with the
center of mass in its ground state. The correlator is real there, and the target is the amplitude
with p cot(delta) = -1/a_s, for which T^-1 = m_N/(4 pi) (1/a_s - sqrt(-m_N E_t)).

coupling_profile  A coupling C(r_n) for each radius, which is the settled form. The profile depends on
                  a, l_max, omega, and E_t, and has to be computed again if one of them is changed.
tune_constant     One coupling at all radii. This form is kept for comparison.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from .basis import HBARC
from .exact2b import RelativeBasis

SCATTERING_LENGTH = {"1S0": -23.7, "3S1": 5.42}     # fm
E_TUNE = -5.0                                       # MeV
E_DEUTERON = -2.2246                                # MeV, input in 3S1 for three nucleons


def target_inverse(E_t, a_s, m_n):
    """T^-1 in 1/(MeV fm^3) at E_t < 0 for p cot(delta) = -1/a_s."""
    if E_t >= 0:
        raise ValueError("the tuning energy has to be negative")
    return m_n/(4*np.pi*HBARC**2)*(1/a_s - np.sqrt(-m_n*E_t)/HBARC)


def channel_amplitude(basis, g, c, left, right):
    """Amplitude between two center-of-mass states for a coupling c that may depend on the radius.

    The arguments left and right are the values of the states at the radii, and g is the matrix
    of RelativeBasis.dress. For a constant c and left = right this is C <left|left> + C^2 G(E) with the
    norm of the state on the lattice, which is one in the continuum.
    """
    c = np.broadcast_to(c, left.shape)
    return amplitude_from_correlator(basis, (c*left) @ g @ (c*right), c, left, right)


def contact_expectation(basis, c, left, right):
    """First term of the amplitude, sum_n left C(r_n) right/k_n, which replaces C_ch."""
    return np.sum(left*c*right/basis.strength)


def amplitude_from_correlator(basis, G, c, left, right):
    """T(E) from the Fourier transform G(E) of the correlator with the sources weighted by C(r).

    For a coupling that depends on the radius, C_ch + C_ch^2 G(E) is replaced by
    <left|C|right> + G(E), where the two sources of the correlator contain C(r).
    """
    return contact_expectation(basis, c, left, right) + np.asarray(G)


def tune_constant(basis, a_s, E_t=E_TUNE, b=None):
    """The constant coupling and the number of couplings in the scanned range with the same amplitude.

    The solution next to the value from T^-1 = 1/C - I(E_t) is returned, or None if there is none.
    """
    p = basis.p
    phi = basis.source_profile(b=b)
    g0 = basis.free_resolvent(E_t + 1.5*p.omega).real
    t_inv = target_inverse(E_t, a_s, p.m_n)
    guess = 1/(t_inv + phi @ g0 @ phi)

    def f(x):               # x = 1/C, multiplied by T so that the zeros of T are not poles
        c = 1/x
        return 1 - t_inv*(c + c**2*(phi @ basis.dress(g0, c) @ phi))

    grid = np.linspace(0.1/guess, 6/guess, 1200)
    val = np.array([f(x) for x in grid])
    roots = []
    for k in np.flatnonzero(val[:-1]*val[1:] < 0):
        x = brentq(f, grid[k], grid[k + 1], xtol=1e-14)
        if abs(f(x)) < 1e-6:        # sign changes at the poles of the amplitude are excluded
            roots.append(1/x)
    if not roots:
        return None, 0
    return min(roots, key=lambda c: abs(1/c - 1/guess)), len(roots)


def coupling_profile(basis, a_s, E_t=E_TUNE, b=None, floor=1e-2, e_cm=None):
    """C(r_n) for which the 0s state has the target amplitude at E_t without a transition to other states.

    The condition is (1/C(r) - I(E_t)) phi_0s = T^-1 phi_0s at every radius, where I(E_t) is the
    loop at C = 0 as a matrix in the radius of the pair. At radii where phi_0s is below floor times
    its maximum the last value is used, since the condition has no numerical meaning there. The energy
    of the center of mass is e_cm, and 3 omega/2 is used if it is not given.
    """
    p = basis.p
    phi = basis.source_profile(b=b)
    g0 = basis.free_resolvent(E_t + (1.5*p.omega if e_cm is None else e_cm)).real
    last = np.flatnonzero(phi >= floor*phi.max())[-1]
    loop = basis.strength*(g0 @ phi)
    x = target_inverse(E_t, a_s, p.m_n) + loop[:last + 1]/phi[:last + 1]
    return 1/np.concatenate([x, np.full(p.n_r - last - 1, x[-1])])


def three_nucleon_couplings(p, floor=1e-2):
    """The parameters p for A = 3 with C_S(r_n) and C_T(r_n) tuned on two nucleons with the same omega.

    In 3S1 the two nucleons with the center of mass in the 0s state have a level at the energy of the
    deuteron, where the inverse of the amplitude is zero. 1S0 is tuned as in wigner_couplings. The argument
    floor is that of coupling_profile.
    """
    basis = RelativeBasis(replace(p, n_nucleons=2))
    s = coupling_profile(basis, SCATTERING_LENGTH["1S0"], floor=floor)
    t = coupling_profile(basis, HBARC/np.sqrt(-p.m_n*E_DEUTERON), E_t=E_DEUTERON, floor=floor)
    return replace(p, n_nucleons=3, c_s=tuple((s + 3*t)/4), c_t=tuple((t - s)/4))


def scattering_couplings(p, extra=10.0):
    """The parameters p for A = 3 with couplings tuned on two nucleons at rest without the penalty.

    The wavefunction of the center of mass is a constant and omega is zero, so that the condition of coupling_profile
    has a meaning at every radius. This is required for a deuteron that moves away from the origin. The wall of
    the two nucleons is farther out by extra (fm). The targets are those of three_nucleon_couplings.
    """
    basis = RelativeBasis(replace(p, n_nucleons=2, omega=0.0, n_r=p.n_r + round(extra/p.a), c_s=0.0, c_t=0.0))
    far = dict(b=1e6, floor=0.0, e_cm=0.0)
    s = coupling_profile(basis, SCATTERING_LENGTH["1S0"], **far)[:p.n_r]
    t = coupling_profile(basis, HBARC/np.sqrt(-p.m_n*E_DEUTERON), E_t=E_DEUTERON, **far)[:p.n_r]
    return replace(p, n_nucleons=3, c_s=tuple((s + 3*t)/4), c_t=tuple((t - s)/4))


def wigner_couplings(p, E_t=E_TUNE):
    """The parameters p with the tuned couplings C_S(r_n) and C_T(r_n).

    The profiles of the two channels are inverted with C_S = (C_1S0 + 3 C_3S1)/4 and
    C_T = (C_3S1 - C_1S0)/4 (Eq. channels). The couplings of the argument are not used.
    """
    basis = RelativeBasis(p)
    c = {ch: coupling_profile(basis, a_s, E_t) for ch, a_s in SCATTERING_LENGTH.items()}
    return replace(p, c_s=tuple((c["1S0"] + 3*c["3S1"])/4), c_t=tuple((c["3S1"] - c["1S0"])/4))
