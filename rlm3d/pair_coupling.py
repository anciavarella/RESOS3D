"""Couplings C(L, r_n) that depend on the angular momentum L of the pair about the origin (Stage 12).

The cutoffs a and l_max act on each nucleon and not on the relative motion of the pair. Therefore, the loop of two
nucleons depends on the momentum of the pair, and for a coupling C(r_n) the binding energy of the deuteron depends on
its angular momentum about the origin. Here one coupling is determined for each L and each radius by the condition

    (1/C(L, r) - I_L(E)) j_L(K r) = T^-1 j_L(K r),    E = E_t + K^2/(4 m),

for two nucleons without the penalty, where I_L is the loop at C = 0 and j_L(K r) is the wavefunction of the pair. Only
two nucleons enter. For omega = 0 the loop is a sum of products of resolvents of one nucleon.
"""
from dataclasses import replace

import numpy as np
from scipy.special import spherical_jn

from .angular import w3j
from .basis import HBARC
from .tuning import E_DEUTERON, E_TUNE, SCATTERING_LENGTH, target_inverse


def allowed(p, cutoff, n_r=None):
    """The angular momenta l <= cutoff*r as an array with the index (radius, l), where cutoff is in fm^-1."""
    r = p.a*np.arange(1, (n_r or p.n_r) + 1)
    top = np.inf if cutoff is None else cutoff*r[:, None] + 1e-9
    return np.broadcast_to(np.arange(p.l_max + 1) <= top, (len(r), p.l_max + 1))


def pair_loops(p, L_values, energies, n_r, cutoff=None):
    """I_L(r, r') at the energies (one for each L) for n_r radii, as a matrix that acts on functions of r.

    With a cutoff a nucleon has only the angular momenta l <= cutoff*r at the radius r.
    """
    r = p.a*np.arange(1, n_r + 1)
    kin = HBARC**2/(2*p.m_n)
    hop = -kin/p.a**2*(np.eye(n_r, k=1) + np.eye(n_r, k=-1))
    levels = []
    for l, on in enumerate(allowed(p, cutoff, n_r).T):
        e, u = np.full(n_r, 1e12), np.zeros((n_r, n_r))     # the levels without a state have no amplitude
        if on.any():
            h = np.diag(2*kin/p.a**2 + kin*l*(l + 1)/r**2) + hop
            e[on], u[np.ix_(on, on)] = np.linalg.eigh(h[np.ix_(on, on)])
        levels.append((e, u))
    products = [(u[:, None, :]*u[None, :, :]).reshape(n_r**2, n_r) for _, u in levels]
    out = []
    for L, E in zip(L_values, energies):
        K = np.zeros(n_r**2)
        for l1 in range(p.l_max + 1):
            for l2 in range(abs(l1 - L), min(p.l_max, l1 + L) + 1):
                if l2 >= l1 and (l1 + l2 + L) % 2 == 0:
                    weight = (2*l1 + 1)*(2*l2 + 1)*w3j(l1, l2, L, 0, 0, 0)**2*(1 if l1 == l2 else 2)
                    D = 1/(E - levels[l1][0][:, None] - levels[l2][0][None, :])
                    K += weight*np.einsum('ak,ak->a', products[l1] @ D, products[l2])
        out.append(K.reshape(n_r, n_r)/(4*np.pi*p.a*r[:, None]**2))
    return r, out


def pair_couplings(p, E_t, t_inverse=0.0, K=0.2, extra=8.0, l_pair=None, cutoff=None):
    """C(L, r_n) in MeV fm^3 for L = 0, ..., l_max and the radii of p.

    t_inverse is the inverse of the amplitude at E_t, which is zero at the energy of the deuteron. The wall of the
    two nucleons is farther out by extra (fm). The couplings with L > l_pair are set to that of l_pair. The
    argument cutoff is that of pair_loops, and the coupling is zero if the pair has no states at a radius.
    """
    l_pair = p.l_max if l_pair is None else min(l_pair, p.l_max)
    Ls = range(l_pair + 1)
    r, loops = pair_loops(p, Ls, [E_t + K**2*HBARC**2/(4*p.m_n)]*len(Ls), p.n_r + round(extra/p.a), cutoff)
    c = []
    for L, I in zip(Ls, loops):
        f = spherical_jn(L, K*r)
        loop = (I @ f)[:p.n_r]
        has_states = loop != 0
        c.append(np.where(has_states, 1/np.where(has_states, t_inverse + loop/f[:p.n_r], 1.0), 0.0))
    return np.array(c + [c[-1]]*(p.l_max - l_pair))


def doublet(p, cutoff=None, d_3=0.0):
    """Three nucleons in the doublet channel with the couplings C(L, r_n) of 3S1 and 1S0."""
    from .exact3b import ThreeNucleons
    T = ThreeNucleons(p, "doublet", d_3, allowed=allowed(p, cutoff))
    T.set_contact([pair_couplings(p, E_DEUTERON, cutoff=cutoff),
                   pair_couplings(p, E_TUNE, target_inverse(E_TUNE, SCATTERING_LENGTH["1S0"], p.m_n), cutoff=cutoff)])
    return T


def free_profile(p, cutoff, energy, extra=2.0, rtol=1e-6, maxiter=8000):
    """The profile D(r_n) for which three nucleons at rest without the penalty have a bound state at the energy.

    The condition is 1/D(r) = I_3 at the energy for a constant wavefunction of the center of mass. In the 0s state of the
    penalty the condition contains the error of the kinetic energy in the region where the wavefunction is small, and the profile
    is then too small at large radii. The wall is farther out by extra (fm), and l_max is increased to cutoff*r at the wall.
    """
    n = p.n_r + round(extra/p.a)
    q = replace(p, omega=0.0, n_r=n, l_max=int(cutoff*p.a*n + 1e-9))
    return doublet(q, cutoff).profile_at(energy, np.ones(n), rtol, maxiter)[:p.n_r]
