"""Three nucleons with contact interactions of zero range in the continuum (Stage 10).

The Skorniakov-Ter-Martirosian (STM) equation is solved for the function of the momentum q between a pair and
the third nucleon, with a cutoff on q. In the quartet channel only the pair 3S1 contributes. In the
doublet channel the pairs 3S1 and 1S0 are coupled, and the three-body interaction H/cutoff^2 is
added. H is fitted to the energy of the triton. Energies are in MeV and momenta in fm^-1.

The energy E of a scattering state is relative to the threshold of the neutron and the deuteron, and
k = sqrt(4 m E/3) is the momentum.
"""
import numpy as np
from scipy.optimize import brentq

from .basis import HBARC, M_N
from .tuning import E_DEUTERON, SCATTERING_LENGTH

E_TRITON = -8.482       # MeV


def exchange(p, q, k2):
    """Exchange of a nucleon in the S wave, for -m times the total energy equal to k2."""
    p, q = np.asarray(p)[..., :, None], np.asarray(q)[..., None, :]
    s = p*p + q*q + k2
    return np.log((s + p*q)/(s - p*q))/(p*q)


class ThreeBody:
    """The STM equation in the channel "quartet" or "doublet" for poles of the pairs given by gamma_t and a_s."""

    def __init__(self, channel, cutoff=20.0, H=None, gamma_t=None, a_s=SCATTERING_LENGTH["1S0"], m_n=M_N,
                 n=160, e_triton=E_TRITON):
        self.scale = m_n/HBARC**2
        self.gamma = np.sqrt(-self.scale*E_DEUTERON) if gamma_t is None else gamma_t
        self.pairs = np.array([self.gamma] if channel == "quartet" else [self.gamma, 1/a_s])
        self.spin = np.array([[-0.5]] if channel == "quartet" else [[0.25, 0.75], [0.75, 0.25]])
        self.cutoff = cutoff
        x, w = np.polynomial.legendre.leggauss(n)       # nodes uniform in log(q + s)
        s = 0.2
        c = np.log1p(cutoff/s)
        self.q = s*np.expm1((x + 1)/2*c)
        self.w = w/2*c*(self.q + s)
        self.H = 0.0
        if channel == "doublet":
            self.H = self.fit(e_triton) if H is None else H

    def _kernel(self, i, j, p, q, k2, H=None):
        extra = 0.0 if len(self.pairs) == 1 else (self.H if H is None else H)/self.cutoff**2
        return self.spin[i, j]*exchange(p, q, k2) + extra

    def _matrix(self, E, H=None):
        """Homogeneous equation at the total energy E < 0, scaled to a unit diagonal without exchange."""
        n, m, q = len(self.q), len(self.pairs), self.q
        A = np.eye(n*m)
        for i in range(m):
            d = np.sqrt(0.75*q*q - self.scale*E) - self.pairs[i]
            for j in range(m):
                A[i*n:(i + 1)*n, j*n:(j + 1)*n] -= (
                    2/np.pi*self._kernel(i, j, q, q, -self.scale*E, H)*self.w*q*q/d[:, None])
        return A

    def fit(self, energy):
        """The value of H with the smallest magnitude for which a level is at the given energy."""
        # the three-body interaction has rank one, so 1/H is a matrix element of the inverse for H = 0
        n, m, q = len(self.q), len(self.pairs), self.q
        d = np.concatenate([np.sqrt(0.75*q*q - self.scale*energy) - g for g in self.pairs])
        u = np.ones(n*m)/d
        v = 2/np.pi*np.tile(self.w*q*q, m)/self.cutoff**2
        return 1/(v @ np.linalg.solve(self._matrix(energy, 0.0), u))

    def levels(self, low=-1e4):
        """Energies of the bound states in MeV between low and the threshold."""
        top = -self.gamma**2/self.scale
        e = top - np.geomspace(1e-4*abs(top), abs(low), 300)
        f = [np.linalg.slogdet(self._matrix(x))[0] for x in e]
        return [brentq(lambda x: np.linalg.det(self._matrix(x)), e[i], e[i + 1])
                for i in range(len(e) - 1) if f[i]*f[i + 1] < 0]

    def momentum(self, E):
        return np.sqrt(4/3*self.scale*np.asarray(E, complex))

    def amplitude(self, E):
        """f(E) in fm, with 1/f = k cot(delta) - i k, for a real or complex E in the upper half plane.

        The pole at q = k is subtracted. The on-shell amplitude has a cut from the exchange of a nucleon that
        starts at one third of the energy of the deuteron below the threshold.
        """
        k = complex(self.momentum(E))
        n, m = len(self.q), len(self.pairs)
        k2 = self.gamma**2 - 0.75*k*k           # -m times the total energy
        p = np.append(self.q, k)
        # unknowns F(q), F(k) for the pair 3S1 and G(q) for 1S0
        size = n + 1 + (m - 1)*n
        A, b = np.zeros((size, size), complex), np.zeros(size, complex)
        pole = (np.log((self.cutoff - k)/(self.cutoff + k)) + 1j*np.pi)/(2*k)
        g = self.w/(self.q**2 - k*k)
        for i in range(m):
            x = p if i == 0 else self.q
            row = slice(0, n + 1) if i == 0 else slice(n + 1, None)
            root = np.sqrt(0.75*x*x + k2 + 0j)
            K = self._kernel(i, 0, x, p, k2)
            A[row, :n] -= 2/np.pi*K[:, :n]*g*self.q**2
            A[row, n] -= 2/np.pi*K[:, n]*k*k*(pole - g.sum())
            b[row] = K[:, n]
            if i == 0:
                A[row, row] += np.diag(0.75/(self.gamma + root))
            else:
                A[row, row] += np.diag(root - self.pairs[1])
            if m == 2:
                A[row, n + 1:] -= 2/np.pi*self._kernel(i, 1, x, self.q, k2)*self.w*self.q**2
        return np.linalg.solve(A, b)[n]

    # amplitude of the LSZ reduction ------------------------------------------------------------------

    def pair_propagator(self, k, E):
        """Amplitude of the pair 3S1 in MeV fm^3 for the relative momentum k at the energy E above the threshold.

        It has a pole with the residue of overlap() at E = 3 k^2/(4 m).
        """
        root = np.sqrt(0.75*np.asarray(k)**2 + self.gamma**2 - self.scale*E + 0j)
        return 4*np.pi/self.scale/(self.gamma - root)

    def overlap(self):
        """Residue Z = 8 pi gamma/m^2 of the pair propagator in MeV^2 fm^3."""
        return 8*np.pi*self.gamma/self.scale**2

    def exchange_amplitude(self, k_left, k_right, E):
        """First term B(k', k; E) of the amplitude, the exchange of a nucleon."""
        left, right = np.atleast_1d(k_left).astype(complex), np.atleast_1d(k_right).astype(complex)
        return -self.scale*self._kernel(0, 0, left, right, self.gamma**2 - self.scale*E)

    def amputated(self, k_left, k_right, E):
        """Matrix T(k', k; E) in 1/(MeV fm^3) of the S wave at fixed momenta, for E with a positive imaginary part.

        It is defined by D - D_disc = tau(k') T(k', k) tau(k), where D is the propagator of the pair and the
        nucleon. The equation T = B + B tau T contains the exchange B of a nucleon.
        """
        k2 = self.gamma**2 - self.scale*E
        left, right = np.atleast_1d(k_left).astype(complex), np.atleast_1d(k_right).astype(complex)
        q, m, n = self.q.astype(complex), len(self.pairs), len(self.q)

        def B(i, j, p, r):
            return -self.scale*self._kernel(i, j, p, r, k2)
        w = self.w*q*q/(2*np.pi**2)
        tau = [4*np.pi/self.scale/(g - np.sqrt(0.75*q*q + k2)) for g in self.pairs]
        A = np.eye(n*m, dtype=complex)
        for i in range(m):
            for j in range(m):
                A[i*n:(i + 1)*n, j*n:(j + 1)*n] -= B(i, j, q, q)*w*tau[j]
        x = np.linalg.solve(A, np.concatenate([B(i, 0, q, right) for i in range(m)]))
        return B(0, 0, left, right) + sum((B(0, j, left, q)*w*tau[j]) @ x[j*n:(j + 1)*n] for j in range(m))

    # amplitude of sources with the wavefunction of the deuteron (quartet) ------------------------------------------------

    def _angle(self, k_left, k_right, f):
        """(1/2) int dx f(k'^2, k^2, k' k x) for the S wave as a matrix."""
        x, w = np.polynomial.legendre.leggauss(80)
        a, b = np.atleast_1d(k_left).astype(complex)[:, None, None], np.atleast_1d(k_right).astype(complex)[None, :, None]
        return np.sum(w/2*f(a*a, b*b, a*b*x), axis=2)

    def deuteron_vertex(self, k, q):
        """b(k, q), the exchange of a nucleon between the state of a deuteron and a nucleon with the momentum k and a pair at one point with the momentum q.

        It is B(k, q) at the energy 3 k^2/(4 m), and it does not depend on the energy.
        """
        return self.scale*self._angle(k, q, lambda a, b, c: 1/(a/4 + b + c + self.gamma**2))

    def deuteron_exchange(self, k_left, k_right, E):
        """The exchange of a nucleon between two states of a deuteron and a nucleon, in the normalization of exchange_amplitude. It is equal to B(k, k; E) for the momentum of the energy."""
        g2 = self.gamma**2
        return self.scale*self._angle(k_left, k_right, lambda a, b, c: (a + b + c + g2 - self.scale*E)/((a + b/4 + c + g2)*(a/4 + b + c + g2)))

    def amputated_deuteron(self, k, E):
        """Matrix T(k', k; E) for sources with the product of the deuteron and a nucleon with the momentum k, in the quartet channel.

        Every momentum k enters through b(k, q). It is equal to amputated for the momentum of the energy.
        """
        if len(self.pairs) != 1:
            raise ValueError("only the quartet channel is implemented")
        q = self.q.astype(complex)
        x = self.deuteron_vertex(k, q)*self.w*q*q/(2*np.pi**2)*self.pair_propagator(q, E)
        return self.deuteron_exchange(k, k, E) + x @ self.deuteron_vertex(k, q).T + x @ self.amputated(q, q, E) @ x.T

    def scattering_amplitude(self, T):
        """f in fm from the amplitude T at the momentum of the energy, f = -(2 m/3) Z T/(2 pi)."""
        return -self.scale/(3*np.pi)*self.overlap()*T

    def k_cot_delta(self, E):
        """k cot(delta) in fm^-1, which is real below the breakup of the deuteron."""
        return 1/self.amplitude(E) + 1j*self.momentum(E)

    def scattering_length(self):
        """-1/(k cot delta) at the threshold, in fm."""
        return -1/self.k_cot_delta(1e-6).real

    def _wavefunction(self, f, k2, s=0.2):
        """Function of p = (p1 - p2)/2 and q = p3 in the x-z plane with the components of PAIR_STATES."""
        def psi(px, pz, qz, qx=0.0):
            q1 = [np.hypot(qx, qz)] + [np.hypot(t*px - qx/2, t*pz - qz/2) for t in (1, -1)]
            den = k2 + px**2 + pz**2 + 0.75*(qx**2 + qz**2)
            out = np.zeros((4,) + np.shape(den))
            for u, a in zip(PAIR_STATES, q1):       # a is the momentum of the third nucleon
                for i in range(len(f)):
                    out += np.multiply.outer(u[i], np.interp(np.log(a + s), np.log(self.q + s), f[i], right=0))
            return out/den
        return psi

    def radius(self, E=E_TRITON, n_p=240, n_x=48):
        """Root mean square distance of the nucleons from their center of mass for the level at E, in fm.

        The wavefunction is the sum over the three pairs of f(q_i) divided by k2 + p^2 + 3 q^2/4. With the
        relative distances r = i grad_p and rho = i grad_q, the sum of the squares is r^2/2 + 2 rho^2/3.
        """
        _, _, vt = np.linalg.svd(self._matrix(E))
        n, k2 = len(self.q), -self.scale*E
        f = vt[-1].reshape(-1, n)
        x, wx = np.polynomial.legendre.leggauss(n_x)
        y, wy = np.polynomial.legendre.leggauss(n_p)
        c, s = np.log1p(self.cutoff/0.2), 0.2
        q = s*np.expm1((y + 1)/2*c)
        wq = wy/2*c*(q + s)
        P, Q, X = np.meshgrid(q, q, x, indexing="ij")
        psi = self._wavefunction(f, k2)
        W = (wq*q*q)[:, None, None]*(wq*q*q)[None, :, None]*wx

        # p in the x-z plane and q along z. The derivatives with respect to the third axis are included.
        px, pz = P*np.sqrt(1 - X**2), P*X
        h = 1e-3*(P + 0.05), 1e-3*(Q + 0.05)
        norm = np.sum(W*np.sum(psi(px, pz, Q)**2, axis=0))
        gp = sum(((psi(px + a*h[0], pz + b*h[0], Q) - psi(px - a*h[0], pz - b*h[0], Q))/(2*h[0]))**2
                 for a, b in ((1, 0), (0, 1)))
        gq = (((psi(px, pz, Q + h[1]) - psi(px, pz, Q - h[1]))/(2*h[1]))**2
              + ((psi(px, pz, Q, h[1]) - psi(px, pz, Q, -h[1]))/(2*h[1]))**2)
        # the function depends on |p|, |q|, and the angle, so the derivative out of the plane of p and q is zero
        return np.sqrt(np.sum(W*np.sum(gp/2 + 2*gq/3, axis=0))/norm/3)


def _pair_states():
    """States of spin and isospin of the pairs (12), (23), and (31) for S = T = 1/2.

    The basis is (S_12, T_12) = (0,0), (0,1), (1,0), (1,1). The first index is the pair, and the second is
    3S1 or 1S0. The relative sign is such that the exchange kernel has the elements 1/4 and 3/4.
    """
    from .exact3b import CYCLE
    U = np.kron(CYCLE, CYCLE)
    e = np.array([[0, 0, 1.0, 0], [0, -1.0, 0, 0]])
    return [e, e @ U.T, e @ U]


PAIR_STATES = _pair_states()
