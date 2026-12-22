"""Amplitudes between the lowest states of the center of mass with one pion exchange (Stage 9).

The exact interaction conserves the state of the center of mass. The truncated basis breaks this
symmetry, and the 0s state is coupled to the states 1s and 0d, which are open for E > 2 omega. The
sources V |phi; N> are constructed for all channels (N, L, j), where L and j are the orbital and total angular
momentum of the relative motion. The matrix of amplitudes is unitary in the space of the open channels, so
p K^-1 = -(4 pi/m) T^-1 + i p is computed as a matrix in the channels with p_N = sqrt(m (z - 2 omega)) for the
excited states. Its elements for 0s do not contain the emission into the excited states.
"""
import numpy as np
from scipy.special import sph_harm_y, spherical_jn

from .angular import cg
from .basis import HBARC
from .exact_ope import SPIN, Resolvent
from .ope import V_PI, w_t, w_y
from .sources import cm_wavefunction, cm_width

CHANNELS = {"1S0": [("0s", 0, 0), ("1s", 0, 0), ("0d", 2, 2)],
            "3S1": [("0s", 0, 1), ("0s", 2, 1), ("1s", 0, 1), ("1s", 2, 1), ("0d", 0, 1), ("0d", 2, 1),
                    ("0d", 2, 2), ("0d", 2, 3)]}
# elements of the tensor operator between (L, j) and (L', j) for S = 1
S12 = {(0, 2, 1): np.sqrt(8), (2, 0, 1): np.sqrt(8), (2, 2, 1): -2.0, (2, 2, 2): 2.0, (2, 2, 3): -4/7}


def radial(R, b, state):
    """Radial function of the center of mass divided by sqrt(4 pi)."""
    if state == "0d":
        return np.sqrt(4/15)*(R/b)**2*cm_wavefunction(R, b)
    return cm_wavefunction(R, b, state)


def vectors(B, momenta, state, L, j, potential=True):
    """V_pi |phi_L(k); j; state>, or the free states if potential is False, for all momenta."""
    p, S, b, lc = B.p, SPIN[B.channel], cm_width(B.p), 2 if state == "0d" else 0
    flat = (B.psi*B.weight).reshape(B.na, -1)
    out = np.zeros((B.dim, len(momenta)))
    for n in range(1, p.n_r + 1):
        for k in range(1, n + 1):
            r1, r2 = B.r[n - 1], B.r[k - 1]
            g = r12, R, s, c = B._geometry(r1, r2)
            f = radial(R, b, state)
            if np.abs(f).max() < 1e-14:
                continue
            th = np.arccos(np.clip(c, -1, 1))
            Th = np.arctan2(r2*np.sqrt(1 - B.z**2), r1 + r2*B.z)
            ang = np.zeros((len(B.comp), len(B.x)))
            for i, (M, sz) in enumerate(B.comp):
                for mc in range(-lc, lc + 1):
                    m = M - mc - sz
                    if abs(m) > L or abs(M - mc) > j:
                        continue
                    ang[i] += (cg(j, M - mc, lc, mc, S, M)*cg(L, m, S, sz, j, M - mc)
                               * sph_harm_y(L, m, th, 0.0).real*(-1)**m
                               * sph_harm_y(lc, mc, Th, 0.0).real)
            h = np.array([4*np.pi*spherical_jn(L, q*r12)/q**L*f*ang for q in momenta])
            h = B._apply_potential(h, g) if potential else h
            v = p.a*r1*r2*flat @ h.reshape(len(momenta), -1).T
            i = B.starts[n - 1] + (k - 1)*B.na
            if k < n:
                out[i:i + B.na] = np.sqrt(2)*v
            else:
                out[i:i + B.ns] = B.U.T @ v
    return out


def born(channel, momenta, r_0):
    """First-order amplitude of one pion exchange in the continuum, divided by the factors k^L.

    The coupling of 3D3 to 3G3 is not included, since the G wave is not one of the channels.
    """
    channels, tensor = CHANNELS[channel], SPIN[channel] == 1
    x, w = np.polynomial.legendre.leggauss(400)
    r, w = 15*(x + 1), 15*w
    y, t, nk = w_y(r, r_0), w_t(r, r_0), len(momenta)
    out = np.zeros((nk*len(channels),)*2)
    f = {L: np.array([spherical_jn(L, k*r)/k**L for k in momenta]) for L in (0, 2)}
    for a, (N, L, j) in enumerate(channels):
        for b, (M, K, i) in enumerate(channels):
            if N == M and i == j:
                v = -3*V_PI*(y*(L == K) + t*S12.get((L, K, j), 0.0)*tensor)
                out[a*nk:(a + 1)*nk, b*nk:(b + 1)*nk] = 4*np.pi*(f[L]*v*w*r**2) @ f[K].T
    return out


class Mixing:
    """Matrix of the amplitudes between the channels (N, L, j) for a tuned OpeReference."""

    def __init__(self, reference, test=(2 + 2j, 10 + 2j, 20 + 2j), tol=1e-8):
        self.R = R = reference
        B, self.channels, self.momenta = R.basis, CHANNELS[R.channel], R.momenta
        nk, nc, b = len(self.momenta), len(self.channels), cm_width(B.p)
        self.shift = np.array([0.0 if N == "0s" else 2*B.p.omega for N, _, _ in self.channels])
        V = np.concatenate([vectors(B, self.momenta, *c) for c in self.channels], axis=1)
        contact = np.zeros((nc, len(B.r)))
        for a, (N, L, _) in enumerate(self.channels):
            if L == 0:
                contact[a] = radial(B.r, b, N)
                V[:, a*nk:(a + 1)*nk] += B.point_vector(R.c*contact[a], int(N == "0d"))[:, None]
        first = (contact*R.c/B.strength) @ contact.T
        d = np.array([N == "0d" for N, _, _ in self.channels])
        first[d[:, None] != d] = 0.0        # different angular momenta of the pair
        self.first = born(R.channel, self.momenta, B.p.r_0) + np.kron(first, np.ones((nk, nk)))
        self.sources = V
        self.resolvent = Resolvent(B, V, R.resolvent.sigma, R.c, tol=tol, test=np.array(test) + R.e_cm)

    def amplitude(self, z):
        """T(z) in MeV fm^3 with the momentum of each channel, and these momenta in fm^-1."""
        p = np.sqrt(self.R.p.m_n*(z - self.shift + 0j))/HBARC
        T, x, nk = self.first + self.resolvent(z + self.R.e_cm), self.momenta**2, len(self.momenta)
        M = np.zeros((nk*len(p), len(p)), complex)
        for a, (_, L, _) in enumerate(self.channels):
            M[a*nk:(a + 1)*nk, a] = p[a]**L*np.array(
                [np.prod([(p[a]**2 - v)/(u - v) for v in x if v != u]) for u in x])
        return M.T @ T @ M, p

    def p_k_inverse(self, z):
        """p K^-1 in fm^-1 of the 0s channels: from T of 0s alone, and from the inverse of the full matrix.

        The third matrix is the inverse of the 0s part of the full matrix K/p. It is equal to the second one
        without mixing and gives a measure of the ambiguity in the removal of the mixing.
        """
        T, p = self.amplitude(z)
        n = int((self.shift == 0).sum())
        f = -4*np.pi*HBARC**2/self.R.p.m_n
        full = f*np.linalg.inv(T) + 1j*np.diag(p)
        return (f*np.linalg.inv(T[:n, :n]) + 1j*np.diag(p[:n]), full[:n, :n],
                np.linalg.inv(np.linalg.inv(full)[:n, :n]))
