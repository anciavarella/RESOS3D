"""Relative motion of two nucleons in the continuum with regulated one pion exchange and a contact term.

The channels are 1S0 and 3S1 coupled to 3D1. The energy E is complex with Im E >= 0. States of the
relative motion are sqrt(4 pi) j_L(p r) times the angular function of the channel, so the amplitude of
the contact interaction is C, and

    T = T_pi + chi chi^T tau ,    p K^-1 = -(4 pi/m) T^-1 + i p ,

where T_pi is the amplitude of one pion exchange alone, chi_L is the value of its scattering wavefunction
at r = 0, and tau is the amplitude of the contact interaction between two states at r = 0. The
contact interaction has zero range. Its coupling occurs only in tau^-1 = 1/C - I_pi(E), where the
divergent constant of the loop I_pi is removed by the scattering length. The radial equation is
solved with finite elements of high order.
"""
import numpy as np
from numpy.polynomial import legendre as leg
from scipy.optimize import brentq
from scipy.special import spherical_jn

from .basis import HBARC, M_N
from .ope import V_PI, w_t, w_y

SPIN_WAVES = {"1S0": (0,), "3S1": (0, 2)}


def potential(r, channel, r_0):
    """One pion exchange in MeV in the space of the partial waves, with the indices (L, L', r).

    tau_1 . tau_2 sigma_1 . sigma_2 = -3 in both channels. In 3S1, tau_1 . tau_2 = -3, and S_12 has the
    elements 0, sqrt(8), and -2.
    """
    r = np.asarray(r, float)
    n = len(SPIN_WAVES[channel])
    V = np.zeros((n, n) + r.shape)
    if r_0 is None:
        return V
    for L in range(n):
        V[L, L] = -3*V_PI*w_y(r, r_0)
    if n == 2:
        t = -3*V_PI*w_t(r, r_0)
        V[0, 1] += np.sqrt(8)*t
        V[1, 0] += np.sqrt(8)*t
        V[1, 1] += -2*t
    return V


def _lobatto(n):
    """Nodes and weights of the Gauss-Lobatto rule with n + 1 points, and the derivative matrix."""
    c = np.zeros(n + 1)
    c[n] = 1
    x = np.concatenate([[-1.0], np.sort(leg.legroots(leg.legder(c)).real), [1.0]])
    P = leg.legval(x, c)
    d = x[:, None] - x[None, :]
    np.fill_diagonal(d, 1.0)
    D = P[:, None]/P[None, :]/d
    np.fill_diagonal(D, 0.0)
    D[0, 0], D[n, n] = -n*(n + 1)/4, n*(n + 1)/4
    return x, 2/(n*(n + 1)*P**2), D


class Continuum:
    """Relative motion in one channel with the regulator r_0, or without one pion exchange (None)."""

    def __init__(self, channel, r_0, a_s=None, m_n=M_N, r_max=30.0, order=16):
        self.channel, self.r_0, self.m_n = channel, r_0, m_n
        self.waves = np.array(SPIN_WAVES[channel])
        edges = np.concatenate([np.linspace(0, 6, 13), np.linspace(6, r_max, 13)[1:]])
        x, w, D = _lobatto(order)
        n = order*(len(edges) - 1) + 1
        self.r, self.w, self.K = np.zeros(n), np.zeros(n), np.zeros((n, n))
        for e, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            s, h = slice(e*order, (e + 1)*order + 1), (hi - lo)/2
            self.r[s] = lo + h*(x + 1)
            self.w[s] += h*w
            self.K[s, s] += D.T @ (w[:, None]*D)/h
        self.scale = m_n/HBARC**2                   # m_N in the units 1/(MeV fm^2)
        self.V = np.zeros((len(self.waves),)*2 + (n,))
        self.V[..., 1:] = potential(self.r[1:], channel, r_0)
        # V_pi vanishes at r = 0 with the regulator, so the node at r = 0 has no contribution
        self.a_s = a_s
        if a_s is not None:
            T_pi, chi, slope = self._solve(0.0)
            t = 4*np.pi*a_s/self.scale - T_pi[0, 0]
            self.constant = chi[0]**2/t - self.scale/(4*np.pi)*slope

    def momentum(self, E):
        return np.sqrt(self.scale*np.asarray(E, complex))

    def functions(self, p):
        """sqrt(4 pi) r j_L(p r)/p^L at the nodes, and the limit for p = 0."""
        out = []
        for L in self.waves:
            if abs(p) < 1e-8:
                out.append(self.r**(L + 1)/(1.0 if L == 0 else 15.0))
            else:
                out.append(self.r*spherical_jn(int(L), p*self.r + 0j)/p**L)
        return np.sqrt(4*np.pi)*np.array(out)

    def _solve(self, E, momenta=None):
        """T_pi and chi divided by p^L for each index, and the slope of the outgoing solution at r = 0.

        The outgoing solution f has the S wave component f(0) = 1 and is regular in the D wave. With
        momenta, the external states have these momenta in place of p, and the index is
        (partial wave, momentum) with the wave slowest.
        """
        p, n, nw = complex(self.momentum(E)), len(self.r), len(self.waves)
        A = np.zeros((nw, n, nw, n), complex)
        i = np.arange(n)
        r2 = np.where(self.r > 0, self.r, 1.0)**2
        for a, L in enumerate(self.waves):
            A[a, :, a, :] += self.K
            A[a, i, a, i] += self.w*(L*(L + 1)/r2 - p**2)
            for b in range(nw):
                A[a, i, b, i] += self.w*self.scale*self.V[a, b]
            # logarithmic derivative of the outgoing function at the largest radius
            R = self.r[-1]
            if abs(p) < 1e-8:
                log = -L/R
            elif L == 0:
                log = 1j*p
            else:                                   # exp(i x) (1 + 3 i/x - 3/x^2) with x = p R
                x = p*R
                log = p*(1j + (6/x**3 - 3j/x**2)/(1 + 3j/x - 3/x**2))
            A[a, -1, a, -1] -= log
        A = A.reshape(nw*n, nw*n)
        free = np.delete(np.arange(nw*n), np.arange(nw)*n)      # u(0) = 0 for all partial waves
        ks = [p] if momenta is None else list(momenta)
        nk = len(ks)
        phi = np.zeros((nw, n, nw*nk), complex)                 # component, node, external state
        for i, k in enumerate(ks):
            f = self.functions(k)
            for a in range(nw):
                phi[a, :, a*nk + i] = f[a]
        s = np.einsum('abr,brj->arj', self.V, phi)
        source = -(self.scale*self.w[:, None]*s).reshape(nw*n, nw*nk)
        rhs = np.concatenate([source, -A[:, [0]]], axis=1)
        x = np.zeros((nw*n, nw*nk + 1), complex)
        x[free] = np.linalg.solve(A[np.ix_(free, free)], rhs[free])
        x[0, -1] = 1.0
        psi, f = x[:, :-1].reshape(nw, n, -1), x[:, -1]
        T = np.einsum('ari,r,arj->ij', s, self.w, phi + psi)
        chi = np.repeat(np.eye(nw)[0], nk) + f @ source/np.sqrt(4*np.pi)
        return T, chi, -(A[0] @ f)

    def born(self, momenta):
        """<phi_L(k)|V_pi|phi_L'(k')> without the factors p^L, with the wave slowest."""
        F = np.array([self.functions(k) for k in momenta])
        out = np.einsum('iar,r,abr,jbr->aibj', F, self.w, self.V, F).real
        return out.reshape((len(self.waves)*len(momenta),)*2)

    def off_shell(self, E, momenta):
        """<phi_L(k)|T(E)|phi_L'(k')> without the factors p^L, with the wave slowest."""
        T, chi, _ = self._solve(E, momenta)
        return T + np.outer(chi, chi)/self.tau_inverse(E)

    def pion(self, E):
        """T_pi(E) in MeV fm^3 and chi(E), both with the factors p^L."""
        T, chi, _ = self._solve(E)
        f = self.momentum(E)**self.waves
        return T*np.outer(f, f), chi*f

    def tau_inverse(self, E):
        """1/tau(E) in 1/(MeV fm^3). For r_0 = None this is m/(4 pi) (1/a_s + i p)."""
        return self.constant + self.scale/(4*np.pi)*self._solve(E)[2]

    def amplitude(self, E):
        """T(E) in MeV fm^3 as a matrix in the partial waves."""
        T, chi = self.pion(E)
        return T + np.outer(chi, chi)/self.tau_inverse(E)

    def p_cot_delta(self, E):
        """p K^-1 in fm^-1."""
        return p_k_inverse(self.amplitude(E), E, self.m_n)

    def bound_state(self, low=-20.0, high=-0.05):
        """Energy of the bound state next to the threshold in MeV, or None.

        tau^-1 has a pole at the energy of a bound state of one pion exchange alone, where the full
        amplitude is regular. These sign changes are excluded by their direction, since tau^-1 increases
        with E at a bound state and changes from positive to negative values at a pole.
        """
        e = np.linspace(low, high, 200)
        f = np.array([self.tau_inverse(x).real for x in e])
        k = np.flatnonzero((f[:-1] < 0) & (f[1:] > 0))
        if not len(k):
            return None
        return brentq(lambda x: self.tau_inverse(x).real, e[k[-1]], e[k[-1] + 1], xtol=1e-10)


def p_k_inverse(T, E, m_n=M_N):
    """p K^-1 = -(4 pi/m) T^-1 + i p in fm^-1 for a matrix T of the partial waves at the energy E."""
    p = np.sqrt(m_n*complex(E))/HBARC
    return -4*np.pi*HBARC**2/m_n*np.linalg.inv(T) + 1j*p*np.eye(len(T))


def phase_shifts(pk, E, m_n=M_N):
    """delta_S, delta_D, and the mixing angle in degrees in the Stapp convention at a real energy."""
    p = np.sqrt(m_n*E)/HBARC
    K = p*np.linalg.inv(np.asarray(pk).real)
    n = len(K)
    S = (np.eye(n) + 1j*K) @ np.linalg.inv(np.eye(n) - 1j*K)
    if n == 1:
        return (np.degrees(np.angle(S[0, 0])/2) % 180,)
    d0, d2 = np.angle(S[0, 0])/2, np.angle(S[1, 1])/2
    sin2e = (S[0, 1]/(1j*np.exp(1j*(d0 + d2)))).real
    if d0 < 0:
        d0, sin2e = d0 + np.pi, -sin2e
    return np.degrees(d0), np.degrees(d2), np.degrees(np.arcsin(np.clip(sin2e, -1, 1))/2)
