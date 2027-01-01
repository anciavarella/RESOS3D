"""Exact evolution of four nucleons with S = 0 and isospin 0 on larger cubic lattices, for states with the full symmetry of the cube.

The state of dd_exact.py for S = 0 has the components A (p up, p down, n up, n down), B (p up, p up, n down, n down), and C (p down, p down, n up, n up). For the total spin 0 the components with equal spins are given by

    B = C = -(A - P A)/2,

where P exchanges the positions of the two protons. Therefore, only A is stored, in the representation of dd_wedge.py with x_2 in the set of the representatives. With the inversion of the cube P A is

    (P A)[x_2, x_3, x_4] = A[x_2, x_2 - x_3, x_2 - x_4].

The exchange of the spins at one site and the scalar product |A|^2 + |B|^2 + |C|^2 = 2 <A|A> - <A|P A> contain only elements with the same x_2.
"""
import numba as nb
import numpy as np

from .dd_channels import cube, deuteron_wave, differences, shells, triton_state
from .dd_wedge import Wedge, _apply
from .sources import CHANNELS as PAIR_CHANNELS


@nb.njit(parallel=True, fastmath=True, cache=True)
def _contact(x, out, second, D, g_1, g_0, d_3):
    """out += the contact interactions of x, with the exchange of the spins of a proton and a neutron at one site."""
    R, N = x.shape[0], x.shape[1]
    mean, h = (g_1 + g_0)/2, (g_1 - g_0)/2
    for n in nb.prange(R*N):
        r, i = n//N, n % N
        s, a, b = second[r], x[r, i], out[r, i]
        for k in range(N):
            # pairs of nucleons at one site, with the first proton at the site 0
            pp, nn, p1, p2, q1, q2 = s == 0, i == k, i == 0, k == s, k == 0, i == s
            if not (pp or nn or p1 or p2 or q1 or q2):
                continue
            v = g_0*(pp + nn) + g_1*(p1 + p2) + mean*(q1 + q2)
            v += d_3*((pp and p1) + (pp and q1) + (p1 and q1) + (q2 and p2))
            b[k] += v*a[k]
            if q1 or q2:
                b[k] -= h*(q1 + q2)*(a[k] - x[r, D[s, i], D[s, k]])


@nb.njit(parallel=True, fastmath=True, cache=True)
def _metric_dot(x, y, second, D, weight):
    """2 <x|y> - <x|P y>."""
    R, N = x.shape[0], x.shape[1]
    total = 0.0
    for n in nb.prange(R*N):
        r, i = n//N, n % N
        d = D[second[r]]
        a, b, c, s = x[r, i], y[r, i], y[r, d[i]], 0.0
        for k in range(N):
            s += a[k]*(2*b[k] - c[d[k]])
        total += weight[r]*s
    return total


@nb.njit(parallel=True, fastmath=True, cache=True)
def _metric(x, out, second, D):
    """out = 2 x - P x."""
    R, N = x.shape[0], x.shape[1]
    for n in nb.prange(R*N):
        r, i = n//N, n % N
        d = D[second[r]]
        a, c, b = x[r, i], x[r, d[i]], out[r, i]
        for k in range(N):
            b[k] = 2*a[k] - c[d[k]]


@nb.njit(parallel=True, cache=True)
def _triton_terms(A, out, second, D, which, move, scale):
    """The component A of _triton_nucleon in dd_channels.py from its function A[w, y, z] with w in the set of the representatives."""
    R, N = A.shape[0], A.shape[1]
    minus = D[0]
    for n in nb.prange(R*N):
        r, i = n//N, n % N
        s = second[r]
        for k in range(N):
            u, v = D[k, i], D[i, k]
            g, h = move[u], move[v]
            out[r, i, k] = scale*(A[r, i, k] + A[r, D[s, k], D[s, i]] + A[which[u], g[minus[i]], g[D[s, i]]] + A[which[v], h[D[s, k]], h[minus[k]]])


class SingletWedge(Wedge):
    """The Hamiltonian and the evolution for S = 0 and isospin 0 on the lattice p of scattering_params(a, L, 0)."""

    def __init__(self, p, dtype=float):
        super().__init__(p, dtype)
        self.g_0, self.D = PAIR_CHANNELS["1S0"].coupling(p)/p.a**3, differences(p.L)
        self.move = cube(p.L)[self.back]                    # a symmetry that maps each site to its representative

    @property
    def triton_shells(self):
        return shells(self.p, "tp")

    def restrict(self, x):
        """The stored elements of a state x[component, x_2, x_3, x_4] of dd_exact.py."""
        return super().restrict(x[0])

    def dot(self, x, y):
        return _metric_dot(x, y, self.second, self.D, self.weight)

    def apply(self, x, out=None):
        out, t = np.empty_like(x) if out is None else out, self.dtype
        _apply(x, out, self.second, self.step, self.source, self.image, t(24*self.p.hopping), t(self.p.hopping), t(0))
        _contact(x, out, self.second, self.D, t(self.g), t(self.g_0), t(self.p.d_3/self.p.a**6))
        return out

    def dual(self, x):
        """The array y with sum_r weight y v = dot(x, v) for all v."""
        out = np.empty_like(x)
        _metric(x, out, self.second, self.D)
        return out

    # States

    def state(self, weights):
        """The state sum_q weights[q] |q> for real coefficients of the shells of dd0."""
        N, D = self.p.n_sites, self.D
        xi, _ = self._functions()
        c = np.zeros(N)
        for w, s in zip(weights, self.shells):
            m = self.members[self.which[self.p.site(s.q)]]
            c[m] = w/np.sqrt(2*s.n)
        use = np.nonzero(c)[0]
        phase = np.exp(2j*np.pi*(self.coordinates[use] @ self.coordinates.T)/self.p.L)
        a = c[use, None]*phase*xi[use]
        out = np.empty(self.shape, self.dtype)
        for r, x2 in enumerate(self.second):
            b = phase.conj()*xi[use][:, D[x2]]
            H = (a.real.T @ b.real - a.imag.T @ b.imag)*np.sqrt(N)
            out[r] = (2*H + H.T)/np.sqrt(3)
        return out

    def triton(self, shell):
        """The state of the channel tp for a shell of triton_shells."""
        p, N = self.p, self.p.n_sites
        a = triton_state(p, shell.q)[1]
        site, images = p.site(shell.q), cube(p.L)
        A = np.zeros(self.shape)
        for Q in self.members[self.which[site]]:
            g = np.argsort(images[np.nonzero(images[:, site] == Q)[0][0]])
            f = a[g][:, g]
            phase = np.exp(-2j*np.pi*(self.coordinates[self.second] @ self.coordinates[Q])/p.L)/N
            for r, c in enumerate(phase):
                A[r] += c.real*f.real - c.imag*f.imag
        out = np.empty(self.shape)
        _triton_terms(A, out, self.second, self.D, self.which, self.move, np.sqrt(N)/(2*np.sqrt(shell.n)))
        return out.astype(self.dtype)

    def overlaps(self, v, breakup=True):
        """The overlaps with the shells of dd0. If breakup is a number, only the overlaps with this number of shells are computed. The states of three clusters are not included for S = 0."""
        N, use = self.p.n_sites, self.shells if isinstance(breakup, bool) else self.shells[:breakup]
        A = self.projected(v, tuple(int(self.which[self.p.site(s.q)]) for s in use))
        return np.array([np.sqrt(1.5*N*s.n)*(deuteron_wave(self.p, s.q) @ a) for s, a in zip(use, A)])
