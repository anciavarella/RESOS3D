"""Tuning of the coupling of one channel with the estimator on the exact two-nucleon correlator.

The tuning is made at an energy E_t < 0 and eps = 0, below the threshold of the two nucleons with the
center of mass in its ground state. The correlator is real there, and the target is the amplitude
with p cot(delta) = -1/a_s, for which T^-1 = m_N/(4 pi) (1/a_s - sqrt(-m_N E_t)).

tune_constant     One coupling at all radii, which is the settled form of the contact interaction.
coupling_profile  A coupling C(r_n) for each radius. This form is a proposal of Stage 2 and is not
                  used by hamiltonian.py.
"""
import numpy as np
from scipy.optimize import brentq

from .basis import HBARC

SCATTERING_LENGTH = {"1S0": -23.7, "3S1": 5.42}     # fm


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
    return np.sum(left*c*right/basis.strength) + (c*left) @ g @ (c*right)


def tune_constant(basis, a_s, E_t=-5.0, b=None):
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


def coupling_profile(basis, a_s, E_t=-5.0, b=None, floor=1e-2):
    """C(r_n) for which the 0s state has the target amplitude at E_t without a transition to other states.

    The condition is (1/C(r) - I(E_t)) phi_0s = T^-1 phi_0s at every radius, where I(E_t) is the
    loop at C = 0 as a matrix in the radius of the pair. At radii where phi_0s is below floor times
    its maximum the last value is used, since the condition has no numerical meaning there.
    """
    p = basis.p
    phi = basis.source_profile(b=b)
    g0 = basis.free_resolvent(E_t + 1.5*p.omega).real
    last = np.flatnonzero(phi >= floor*phi.max())[-1]
    loop = basis.strength*(g0 @ phi)
    x = target_inverse(E_t, a_s, p.m_n) + loop[:last + 1]/phi[:last + 1]
    return 1/np.concatenate([x, np.full(p.n_r - last - 1, x[-1])])
