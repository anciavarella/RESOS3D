"""Exact evolution of four nucleons with S = 2 on cubic lattices with up to 12^3 sites, for states with the full symmetry of the cube.

The state of dd_exact.py is x[x_2, x_3, x_4] with the first nucleon at the origin. A state with the symmetry of the cube satisfies x[g x_2, g x_3, g x_4] = x[x_2, x_3, x_4] for all 48 symmetries g. Therefore, only the
elements with x_2 in the set of the representatives r of momentum_orbits are stored, as an array [r, x_3, x_4], and the scalar product contains the number of images of r. The number of elements is smaller than L^9 by a
factor of 6 for L = 4, 15 for L = 8, and 21 for L = 12.

The hopping of the nucleons is applied in the space of the positions. After a step of the first nucleon all positions are translated, and after a step of the first or the second nucleon x_2 is rotated to its representative.
The overlaps with the states of the channels dd and dpn are obtained from the projection of the second pair onto the deuteron with the momentum -P for each representative P.
"""
from functools import lru_cache

import numba as nb
import numpy as np

from .cubic import CubicParams
from .dd_channels import cube, deuteron_wave, differences, momentum_orbits, shells
from .dd_cubic import deuteron_energy, pair_energies
from .dd_exact import Recursion
from .sources import CHANNELS as PAIR_CHANNELS


@nb.njit(parallel=True, fastmath=True, cache=True)
def _apply(x, out, second, step, source, image, diagonal, hopping, g):
    R, N = x.shape[0], x.shape[1]
    for n in nb.prange(R*N):
        r, i = n//N, n % N
        row = out[r, i]
        own = x[r, i]
        for k in range(N):
            row[k] = 0
        for d in range(6):
            y, s = x[r, step[d, i]], step[d]
            for k in range(N):
                row[k] += y[k] + own[s[k]]
        for d in range(12):
            s = image[r, d]
            y = x[source[r, d], s[i]]
            for k in range(N):
                row[k] += y[s[k]]
        c = diagonal
        if i == 0:
            c += g
        if i == second[r]:
            c += g
        for k in range(N):
            row[k] = c*own[k] - hopping*row[k]
        row[0] += g*own[0]
        row[second[r]] += g*own[second[r]]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _dot(x, y, weight):
    R, N = x.shape[0], x.shape[1]
    total = 0.0
    for n in nb.prange(R*N):
        a, b, s = x[n//N, n % N], y[n//N, n % N], 0.0
        for k in range(N):
            s += a[k]*b[k]
        total += weight[n//N]*s
    return total


@nb.njit(parallel=True, fastmath=True, cache=True)
def _add(w, v, c):
    """w += c v."""
    R, N = w.shape[0], w.shape[1]
    for n in nb.prange(R*N):
        a, b = w[n//N, n % N], v[n//N, n % N]
        for k in range(N):
            a[k] += c*b[k]


@nb.njit(parallel=True, cache=True)
def _collect(W, M, sign, element, momentum):
    """W[P, g y] += M[y, g^-1 P] for the elements g that generate the images of one representative. M contains the real and the imaginary part for one momentum of each pair Q and -Q."""
    for P in nb.prange(W.shape[0]):
        for n in range(element.shape[0]):
            q, s, g = momentum[n, P], sign[n, P], element[n]
            for y in range(M.shape[1]):
                W[P, g[y]] += M[0, y, q] + 1j*s*M[1, y, q]


@lru_cache(maxsize=None)
def breakup_orbits(p, P):
    """Energies and wavefunctions of breakup_states in dd_channels.py in the basis of the orbits of k, as (energies, u[orbit, state], label[k], size). The function of the state n is u[label, n]/size^(1/2)."""
    L, N = p.L, p.n_sites
    images, site = cube(L), (P[0]*L + P[1])*L + P[2]
    little, swap = images[images[:, site] == site], differences(L)[site]
    label = np.minimum(little.min(axis=0), little[:, swap].min(axis=0))
    label = np.unique(label, return_inverse=True)[1].ravel()
    size = np.bincount(label)
    e = np.bincount(label, pair_energies(p, 2*np.pi*np.array(P)/L).ravel())/size
    g = PAIR_CHANNELS["3S1"].coupling(p)/p.a**3
    E, u = np.linalg.eigh(np.diag(e) + g/N*np.sqrt(np.outer(size, size)))
    return E[1:] + deuteron_energy(p, 2*np.pi*np.array(P)/L) - 2*deuteron_energy(p), u[:, 1:], label, size


class Wedge:
    """The Hamiltonian and the evolution for S = 2 on the lattice p."""

    def __init__(self, p: CubicParams, dtype=float):
        self.p, self.dtype = p, dtype
        L, N = p.L, p.n_sites
        orbits, images, D = momentum_orbits(L), cube(L), differences(L)
        self.second = np.array([(q[0]*L + q[1])*L + q[2] for q, _ in orbits])
        self.weight = np.array([float(len(m)) for _, m in orbits])
        self.members = [m for _, m in orbits]
        self.g = PAIR_CHANNELS["3S1"].coupling(p)/p.a**3
        which = np.empty(N, int)                        # number of the representative
        for n, m in enumerate(self.members):
            which[m] = n
        back = np.argmax(images == self.second[which][None, :], axis=0)     # a symmetry that maps the site to its representative
        c = np.array(p.coordinates())
        unit = [p.site(s*np.eye(3, dtype=int)[k]) for k in range(3) for s in (1, -1)]
        self.step = np.array([D[:, u] for u in unit])
        R = len(orbits)
        self.source, self.image = np.empty((R, 12), int), np.empty((R, 12, N), np.int64)
        for r, x2 in enumerate(self.second):
            for d in range(6):
                y = self.step[d, x2]
                self.source[r, [d, d + 6]] = which[y]
                self.image[r, d] = images[back[y]]                          # step of the second nucleon
                self.image[r, d + 6] = images[back[y]][self.step[d]]        # step of the first nucleon
        self.shells = shells(p, "dd")
        self.coordinates = c
        self.which, self.back = which, back

    @property
    def shape(self):
        return (len(self.second), self.p.n_sites, self.p.n_sites)

    def restrict(self, x):
        """The stored elements of a state x[x_2, x_3, x_4] of dd_exact.py."""
        return np.asarray(x).reshape((self.p.n_sites,)*3)[self.second].astype(self.dtype)

    def dot(self, x, y):
        return _dot(x, y, self.weight)

    def apply(self, x, out=None):
        out = np.empty_like(x) if out is None else out
        t = self.dtype
        _apply(x, out, self.second, self.step, self.source, self.image, t(24*self.p.hopping), t(self.p.hopping), t(self.g))
        return out

    # States and overlaps

    @lru_cache(maxsize=None)
    def _functions(self):
        """xi[Q, x_3] and the function eta[Q, y] of _pair_product for all momenta Q, such that the pair functions are exp(i Q x_3) xi and exp(-i Q x_4) eta(x_2 - x_4)."""
        N, L = self.p.n_sites, self.p.L
        images, minus = cube(L), differences(L)[0]
        rows = np.empty((N, N), complex)
        for n, (P, m) in enumerate(momentum_orbits(L)):
            f = np.fft.fftn(deuteron_wave(self.p, P).reshape((L,)*3)).ravel()/N         # sum_k phi(k) exp(-i k x)/N
            for Q in m:
                g = images[self.back[Q]]                # g Q = P
                rows[Q] = f[g]
        # h_(-Q)(k) = phi_Q(-k), so that eta_Q is equal to xi_Q
        return rows, minus

    def state(self, weights):
        """The state sum_q weights[q] |q> for real coefficients of the shells of dd in the order of shells."""
        N, D = self.p.n_sites, differences(self.p.L)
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
            out[r] = H - H.T
        return out

    @lru_cache(maxsize=None)
    def _projection(self, use=None):
        """Momenta Q and phases for projected. Only those required for the representatives use are included."""
        N, L = self.p.n_sites, self.p.L
        use = np.arange(len(self.second)) if use is None else np.array(use)
        images, minus = cube(L), differences(L)[0]
        inverse = np.argsort(images, axis=1)
        half = np.nonzero((np.arange(N) <= minus) & np.isin(self.which, use))[0]
        position = np.empty(N, int)
        position[half] = np.arange(len(half))
        sign = np.where(np.arange(N) <= minus, 1.0, -1.0)
        position[minus[half]] = np.arange(len(half))
        jobs = []
        for r, m in enumerate(self.members):
            g = inverse[self.back[m]]                   # g r = x_2
            Q = images[self.back[m]][:, self.second[use]]    # g^-1 P
            jobs.append((g, position[Q], sign[Q]))
        xi, _ = self._functions()
        phase = np.exp(-2j*np.pi*(self.coordinates[half] @ self.coordinates.T)/L)
        return half, xi[half], phase, jobs

    def projected(self, v, use=None):
        """A[P, k] = sum_(x_2 x_4) h_(-P)(x_2, x_4) v(x_2, x_3, x_4) in the space of the momentum k of the proton of the first pair, for all representatives P or those with the numbers in the tuple use."""
        N, L, D = self.p.n_sites, self.p.L, differences(self.p.L)
        half, xi, phase, jobs = self._projection(use)
        momenta = self.second if use is None else self.second[list(use)]
        real = np.float32 if self.dtype == np.float32 else float
        W = np.zeros((len(momenta), N), complex)
        M = np.empty((2, N, len(half)), real)
        for r, x2 in enumerate(self.second):
            b = (phase*xi[:, D[x2]]).T
            M[0], M[1] = v[r] @ b.real.astype(real), v[r] @ b.imag.astype(real)
            _collect(W, M, jobs[r][2], jobs[r][0], jobs[r][1])
        W *= np.exp(2j*np.pi*(self.coordinates[momenta] @ self.coordinates.T)/L)
        return np.fft.fftn(W.reshape((-1,) + (L,)*3), axes=(1, 2, 3)).reshape(-1, N).real/N

    def overlaps(self, v, breakup=True):
        """The overlaps with the shells of dd in the order of shells, followed by those with the states of dpn in the order of breakup_energies. If breakup is a number, only the overlaps with this number of shells of dd are computed."""
        N = self.p.n_sites
        if breakup is not True and breakup is not False:
            numbers = [int(self.which[self.p.site(s.q)]) for s in self.shells[:breakup]]
            A = self.projected(v, tuple(numbers))
            return np.array([2*np.sqrt(N*s.n/2)*(deuteron_wave(self.p, s.q) @ a) for s, a in zip(self.shells, A)])
        A = self.projected(v)
        dd = [2*np.sqrt(N*s.n/2)*(deuteron_wave(self.p, s.q) @ A[self.which[self.p.site(s.q)]]) for s in self.shells]
        rest = []
        if breakup:
            for n, (P, m) in enumerate(momentum_orbits(self.p.L)):
                _, u, label, size = breakup_orbits(self.p, P)
                rest.append(2*np.sqrt(N*len(m))*((np.bincount(label, A[n])/np.sqrt(size)) @ u))
        return np.concatenate([dd] + rest)

    def breakup_energies(self):
        return np.concatenate([breakup_orbits(self.p, P)[0] for P, _ in momentum_orbits(self.p.L)])

    def recursion(self, v, t_max, tol=1e-9, breakup=True, max_steps=4000, report=None):
        """The Recursion of dd_exact.py for the overlaps with all states of dd and with those of dpn. The state v is overwritten."""
        norm = self.dot(v, v)
        _add(v, v, self.dtype(1/np.sqrt(norm) - 1))
        old, w = np.zeros_like(v), np.empty_like(v)
        alpha, beta, overlaps = [], [], []
        for k in range(max_steps):
            overlaps.append(self.overlaps(v, breakup))
            self.apply(v, w)
            alpha.append(self.dot(v, w))
            _add(w, v, self.dtype(-alpha[-1]))
            if k:
                _add(w, old, self.dtype(-beta[-1]))
            beta.append(np.sqrt(self.dot(w, w)))
            done = beta[-1] < 1e-9*max(1.0, abs(alpha[0]))
            if done or k >= 8 and k % 10 == 0:
                out = Recursion(norm, np.array(alpha), np.array(beta), np.array(overlaps))
                if report:
                    report(k, out.error(t_max))
                if done or out.error(t_max) < tol:
                    return out
            _add(w, w, self.dtype(1/beta[-1] - 1))
            old, v, w = v, w, old
        raise RuntimeError("the recursion is not converged")
