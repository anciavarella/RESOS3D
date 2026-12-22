"""Estimators of the amplitude with one pion exchange, and the tuning of the contact interaction.

With V = C + V_pi the amplitude between the states phi_L(p) of the relative motion is
T = <phi|V|phi> + <phi|V G V|phi>. Two estimators are used.

full   The sources are V |phi_L(k_i); 0s> for a few fixed momenta k_i. Their correlators give the amplitude
       between states with these momenta, which is an even and analytic function of the momenta after
       the factors p^L are divided out. The amplitude at p = sqrt(m (E + i eps)) follows from the
       interpolation in both momenta. The interpolation replaces sources that depend on the energy.
point  The source is C |r12 = 0; 0s>, as without one pion exchange. The correlator gives tau(E), and
       T = T_pi + chi chi^T tau, where T_pi and chi are taken from the solution in the continuum.

The amplitude at the momentum p(E_t) cannot be used for the tuning at E_t = -5 MeV, since the left-hand cut
of one pion exchange starts at E = -m_pi^2/(4 m) = -5.07 MeV. Two other conditions are provided.

tau      The amplitude tau(E_t) of the point source is that of the continuum. Without one pion exchange
         this is the condition of coupling_profile.
forward  The amplitude between states with zero momentum at E_t is that of the continuum.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import newton

from .basis import HBARC
from .continuum import Continuum
from .exact_ope import CoupledBasis, Resolvent
from .sources import cm_wavefunction, cm_width
from .tuning import E_TUNE, SCATTERING_LENGTH


def momentum_nodes(n, e_max=20.0, m_n=938.92):
    """Chebyshev nodes in k^2 for the energies between 0 and e_max in MeV, in fm^-1."""
    e = e_max/2*(1 + np.cos(np.pi*(np.arange(n) + 0.5)/n))
    return np.sqrt(m_n*e)/HBARC


def interpolate(T, momenta, p, waves):
    """The matrix T of the states (L, k_i) at the complex momentum p, with the factors p^L."""
    x, y = np.asarray(momenta)**2, p**2
    lag = np.array([np.prod([(y - b)/(a - b) for b in x if b != a]) for a in x])
    n = len(x)
    M = np.zeros((n*len(waves), len(waves)), complex)
    for w, L in enumerate(waves):
        M[w*n:(w + 1)*n, w] = lag*p**L
    return M.T @ T @ M


class OpeReference:
    """Exact lattice amplitudes of one channel with the tuned coupling C_ch(r_n)."""

    def __init__(self, p, channel, a_s=None, tuning="tau", E_t=E_TUNE, n_momenta=4, floor=1e-2,
                 test=(2 + 2j, 10 + 2j, 20 + 2j)):
        self.p, self.channel = p, channel
        self.basis = B = CoupledBasis(p, channel)
        self.continuum = Continuum(channel, p.r_0, SCATTERING_LENGTH[channel] if a_s is None else a_s)
        self.phi = cm_wavefunction(B.r, cm_width(p))
        self.e_cm, self.momenta = 1.5*p.omega, momentum_nodes(n_momenta)
        sigma = E_t + self.e_cm
        self.c = self._tune(tuning, E_t, B.factor(sigma), floor)
        self.contact = np.sum(self.phi**2*self.c/B.strength)    # <0s|C|0s>
        # the sources C |r12 = 0; 0s> and V_pi |phi_L(k_i); 0s>, with the partial wave slowest
        self.vectors = np.concatenate([B.point_vector(self.c*self.phi)[:, None],
                                       B.pion_vectors(self.momenta)], axis=1)
        self.resolvent = Resolvent(B, self.vectors, sigma, self.c,
                                   test=np.array(test) + self.e_cm)
        self.born = self.continuum.born(self.momenta)

    def _tune(self, tuning, E_t, factors, floor):
        B, phi, cont = self.basis, self.phi, self.continuum
        X = np.array([B.point_vector(e, q) for q in range(len(B.pairs)) for e in np.eye(len(phi))]).T
        w = B.pion_vectors([0.0])[:, [0]]
        Y = -B.solve(factors, np.concatenate([X, w], axis=1))   # (E_t - H)^(-1) without contact
        g = np.concatenate([X, w], axis=1).T @ Y
        n, k = len(phi), np.tile(B.strength, len(B.pairs))
        last = np.flatnonzero(phi >= floor*phi.max())[-1]

        def profile(x):
            """C(r) for which the 0s state has tau = 1/x without a transition to other s states.

            In 3S1 the tensor force on the lattice couples the pair to the d states of the center of
            mass, where the same C(r) acts. This part of the loop depends on C and is iterated.
            """
            loop, c = g[:n, :n], None
            for _ in range(100):
                y = x + (B.strength*(loop @ phi))[:last + 1]/phi[:last + 1]
                new = 1/np.concatenate([y, np.full(n - last - 1, y[-1])])
                if len(k) == n or (c is not None and np.abs(new/c - 1).max() < 1e-11):
                    return new
                c = new if c is None else (c + new)/2
                d = slice(n, 2*n)
                loop = g[:n, :n] + g[:n, d] @ np.linalg.solve(np.diag(1/(c*B.strength)) - g[d, d], g[d, :n])
            raise RuntimeError("the coupling did not converge")

        x0 = cont.tau_inverse(E_t).real
        if tuning == "tau":
            return profile(x0)
        if tuning != "forward":
            raise ValueError(f"unknown tuning condition {tuning}")
        target = cont.off_shell(E_t, [0.0])[0, 0].real
        born = cont.born([0.0])[0, 0]
        f0 = np.concatenate([phi, np.zeros(len(k) - n)])
        chi = f0/k + g[:-1, -1]             # overlap of the points with (1 + G V_pi)|phi>
        t_pi = born + g[-1, -1]

        def f(y):                           # y is the target of tau
            c = np.tile(profile(1/y), len(B.pairs))
            return t_pi + chi @ np.linalg.solve(np.diag(1/(c*k)) - g[:-1, :-1], chi) - target

        # for one center-of-mass state the amplitude is a linear function of tau, which suits a secant
        return profile(1/newton(f, 1/x0, x1=0.9/x0, tol=1e-11/abs(x0), maxiter=100))

    def tau(self, z):
        """Amplitude of the point source at the complex energy z = E + i eps."""
        return self.contact + self.resolvent(z + self.e_cm)[0, 0]

    def off_shell(self, z, g=None):
        """Amplitude between the states with the fixed momenta.

        g is the matrix of the Fourier transforms of the correlators of the sources in vectors. It is taken
        from the exact resolvent if it is not given.
        """
        g, n = self.resolvent(z + self.e_cm) if g is None else g, len(self.momenta)
        T = g[1:, 1:] + self.born
        T[:n] += g[0, 1:]
        T[:, :n] += g[1:, [0]]
        T[:n, :n] += g[0, 0] + self.contact
        return T

    def amplitude(self, z, estimator="full", g=None):
        """T(E + i eps) in MeV fm^3 as a matrix in the partial waves, from g if it is given."""
        cont = self.continuum
        if estimator == "full":
            return interpolate(self.off_shell(z, g), self.momenta, complex(cont.momentum(z)), cont.waves)
        T, chi = cont.pion(z)
        return T + np.outer(chi, chi)*(self.tau(z) if g is None else self.contact + g[0, 0])

    def bound_state(self):
        """Lowest level minus the energy of the center of mass in MeV."""
        return self.resolvent.sigma + 1/self.resolvent.theta.max() - self.e_cm


def tuned_references(p, **options):
    """The parameters with C_S(r_n) and C_T(r_n) tuned with one pion exchange, and the two references."""
    refs = {ch: OpeReference(p, ch, **options) for ch in SCATTERING_LENGTH}
    s, t = refs["1S0"].c, refs["3S1"].c
    return replace(p, c_s=tuple((s + 3*t)/4), c_t=tuple((t - s)/4)), refs


def real_axis(pk, z, waves, m_n=938.92):
    """Estimate of p K^-1 at the energy Re z from its value at z = E + i eps.

    The functions p^L (p K^-1) p^L' are analytic and real at eps = 0, so their real part is used, with an
    error of order eps^2.
    """
    q, p = (np.sqrt(m_n*complex(e))/HBARC for e in (z, z.real))
    f, g = q**np.array(waves), p.real**np.array(waves)
    return (pk*np.outer(f, f)).real/np.outer(g, g)
