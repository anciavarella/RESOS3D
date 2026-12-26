"""RESOS estimator for two deuterons with S = 2 and zero momentum on the cubic lattice, with the exact evolution of four nucleons.

The source is O^dag = D_0^dag D_0^dag, where D_0 is the bound state of a proton and a neutron with zero momentum and the energy E_d in the same box. The source contains no other state of two nucleons, so that the overlap factors
of the LSZ reduction are one. With z = E + i epsilon relative to the threshold 2 E_d and

    G(z) = -i int_0^inf dt exp(i (z + 2 E_d) t) <0| O(t) O^dag |0>,

the part without an interaction and an exchange of nucleons is 2/z, and the LSZ reduction for zero momenta gives V z^2 [G(z)/2 - 1/z] with V = (L a)^3. The norm n = <0| O O^dag |0> is smaller than 2 because of the exchange of
nucleons, which gives the term V z (n/2 - 1). It vanishes at the threshold and is larger than the rest of the amplitude for z of a few MeV. It is subtracted, so that

    T(z) = V {z^2 [G(z)/2 - 1/z] - z (n/2 - 1)} = (V/2) <0| O [H' + H' (z - H')^-1 H'] O^dag |0>,      H' = H - 2 E_d,

which is the estimator C + C^2 G with the interaction in the source.

It is normalized such that T = 4 pi a_dd/M at z = 0 in a large box for the mass M of the deuteron. At finite z the scattering length is obtained from

    1/a_dd(z) = 4 pi/(M T(z)) - i sqrt(M z),

which is the estimator of p_cot_delta_complex in estimator.py with the opposite sign. The imaginary part measures the violation of unitarity and the distance from the threshold. This is the form for an infinite volume. The dependence on the box and on z is determined by calculations and is not corrected.

The momenta of the sources are zero and not those of the energy z, so that 1/a_dd(z) contains terms of the order z. The state has the total momentum zero, and one proton is kept at the origin. The Hamiltonian is real, and the
resolvent is computed from the Lanczos coefficients of the source, which contain all energies and times.
"""
import numpy as np
import scipy.fft as fft
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from .basis import HBARC
from .cubic import lattice_params
from .sources import CHANNELS


def pair_energies(p, P, L=None):
    """Energies e(k) + e(P - k) in MeV for the total momentum P in units of 1/a on L^3 sites."""
    L = L or p.L
    k = 2*np.pi*np.arange(L)/L
    e = [2*p.hopping*(2 - np.cos(k) - np.cos(q - k)) for q in P]
    return e[0][:, None, None] + e[1][None, :, None] + e[2][None, None, :]


def deuteron_energy(p, P=(0.0, 0.0, 0.0), L=None):
    """Energy of the bound state with the total momentum P, from 1 = (g/L^3) sum_k 1/(E - e_k)."""
    g, e = CHANNELS["3S1"].coupling(p)/p.a**3, pair_energies(p, P, L)
    low = e.min()
    return brentq(lambda x: g*np.mean(1/(low - x - e)) - 1, 1e-9, 2*abs(g), xtol=1e-12)*-1 + low


def coupling_for_binding(a, B, L=48):
    """The parameter a_3s1 of lattice_params in fm for which the energy of the deuteron on the infinite lattice is -B in MeV."""
    return brentq(lambda x: deuteron_energy(lattice_params(a, 2, a_3s1=x), L=L) + B, 0.3*HBARC/np.sqrt(938.9*B), 3*HBARC/np.sqrt(938.9*B), xtol=1e-10)


def deuteron_mass(p, L=48, q=0.05):
    """Kinetic mass of the deuteron on the lattice in MeV, from the energies at small momenta in a large box."""
    q0 = 2*np.pi/L if q is None else q
    e = [deuteron_energy(p, (x, 0.0, 0.0), L) for x in (0.0, q0)]
    return HBARC**2*q0**2/p.a**2/(2*(e[1] - e[0]))


class DeuteronPair:
    """Two deuterons with zero momentum in the box of p."""

    def __init__(self, p, workers=1, dtype=float):
        self.p, self.workers, self.dtype = p, workers, dtype
        L, N = p.L, p.n_sites
        self.g = CHANNELS["3S1"].coupling(p)/p.a**3
        self.E_d = deuteron_energy(p)
        phi = np.fft.ifftn(1/(pair_energies(p, (0, 0, 0)) - self.E_d)).real
        phi /= np.linalg.norm(phi)                      # D_0 has the coefficients phi(r_p - r_n)/L^(3/2)
        c = np.array(p.coordinates())
        difference = lambda x, y: (((x - y) % L) @ np.array([L*L, L, 1]))
        table = np.array([difference(x, c) for x in c])                         # site of x - y
        f, F = phi.ravel(), phi.ravel()[table]                                  # phi(j - n)
        minus = table[0]                                                       # site of -m
        # S[j, m, n] = phi(-m) phi(j - n) - phi(j - m) phi(-n) for the first proton at the origin
        s = f[minus][None, :, None]*F[:, None, :] - F[:, :, None]*f[minus][None, None, :]
        self.source = (s/N**0.5).astype(dtype)         # the sum over the N positions of the first proton is included in the norm
        self.shape = (L,)*9
        e = (2*p.hopping*(1 - np.cos(2*np.pi*np.arange(L)/L)))
        half = L//2 + 1                                 # momenta of the last axis in the real transform
        k = np.ogrid[tuple(slice(half if i == 8 else L) for i in range(9))]
        self.kinetic = (sum(e[q] for q in k) + sum(e[(k[i] + k[i + 3] + k[i + 6]) % L] for i in range(3))).astype(dtype)
        i, j = np.ogrid[:N, :N]
        zero, equal = np.arange(N) == 0, i == j
        self.contact = (self.g*(zero[None, :, None]*1.0 + zero[None, None, :] + equal[:, :, None] + equal[:, None, :])).astype(dtype)

    def apply(self, x):
        """The Hamiltonian for x[j, m, n]."""
        axes = tuple(range(9))
        y = fft.rfftn(x.reshape(self.shape), axes=axes, workers=self.workers)
        y *= self.kinetic
        y = fft.irfftn(y, s=self.shape, axes=axes, workers=self.workers, overwrite_x=True).reshape(x.shape)
        return y + self.contact*x

    def lanczos(self, steps, report=None):
        """The norm <0| O O^dag |0> and the Lanczos coefficients of the source."""
        dot = lambda x, y: float(np.vdot(x, y))
        v = self.source
        norm = dot(v, v)
        v, old, alpha, beta = v/self.dtype(np.sqrt(norm)), None, [], []
        for i in range(steps):
            w = self.apply(v)
            alpha.append(dot(v, w))
            w -= self.dtype(alpha[-1])*v
            if old is not None:
                w -= self.dtype(beta[-1])*old
            beta.append(np.sqrt(dot(w, w)))
            if beta[-1] < 1e-9:
                break
            old, v = v, w/self.dtype(beta[-1])
            if report is not None:
                report(i)
        return norm, np.array(alpha), np.array(beta)


class PairAmplitude:
    """The amplitude from the Lanczos coefficients."""

    def __init__(self, p, E_d, norm, alpha, beta, steps=None):
        n = steps or len(alpha)
        self.p, self.E_d, self.volume = p, E_d, (p.L*p.a)**3
        self.energies, u = eigh_tridiagonal(alpha[:n], beta[:n - 1])
        self.energies = self.energies - 2*E_d           # relative to the threshold
        self.weights = norm*u[0]**2

    def correlator(self, t):
        """<0| O(t) O^dag |0> exp(2 i E_d t), in which the part without an interaction is 2."""
        return np.exp(-1j*np.outer(t, self.energies)) @ self.weights

    def T(self, z, t_max=np.inf):
        """T(z) in MeV fm^3 for complex energies z relative to the threshold, with the connected correlator set to zero after t_max."""
        z = np.atleast_1d(np.asarray(z, complex))
        d = z[:, None] - self.energies
        cut = (lambda x: 1.0) if np.isinf(t_max) else (lambda x: 1 - np.exp(1j*x*t_max))
        G = np.sum(self.weights*cut(d)/d, axis=1)
        return self.volume*(z**2*(G/2 - cut(z)/z) - z*(self.weights.sum()/2 - 1))


def inverse_length(T, z, mass):
    """1/a_dd(z) in fm^-1 from the amplitude for the mass of the deuteron in MeV."""
    return 4*np.pi*HBARC**2/(mass*np.asarray(T)) - 1j*np.sqrt(mass*np.asarray(z, complex))/HBARC
