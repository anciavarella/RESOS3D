"""Two deuterons with S = 2 on the cubic lattice from two separately evolved pair operators with a mean field from the other pair.

The method is that of pair_field.py. All nucleons have spin up, so that only the N = L^3 modes s_i of the protons and o_m of the neutrons are required, and the only interaction is g = C_3S1/a^3 for a proton
and a neutron at one site. The operator is O = sum_R F(R) D(0) D(R) in place of the operator with total momentum zero, which gives the same correlator with a sink of total momentum zero. D(R) contains the bound
states of a proton and a neutron on the lattice with all total momenta P,

    D(R) = L^(-3/2) sum_P exp(-i P R) D_P,

so that <0| D(0)(t) is known exactly from the energies E_P. The second operator is

    B(t) = sum x[i, m] o_m s_i + (1/2) sum y[k, i, j, m] (s^dag_k o_m s_j s_i - (s <-> o)),

where y is antisymmetric in i and j. The terms c^dag c^dag c c c c are deleted, or replaced by their contractions with the density rho of the other pair. The equations are those of PairRankThree in pair_field.py for this
interaction, which changes only elements with equal sites apart from the factors g rho[i, i] of the legs. The kinetic term is applied exactly, and the rest is integrated with the fourth order Runge-Kutta method in the interaction
picture.

field   none     the terms above the rank are deleted
        second   the density of <0| D(0)(t) in D(R)
        both     also the density of <0| D(R)(t) in D(0)
The function momentum_correlator uses D_P D_(-P) in place of the sum over R. The density of the other deuteron is then uniform, and the two operators are equivalent for P = 0.

rank    2: only x is kept. 3: x and y are kept. The rank 4 is exact
"""
import itertools

import numpy as np

from .cubic import CubicParams
from .sources import CHANNELS

FIELDS = ("none", "second", "both")


class TwoDeuterons:
    """The bound states of the pair, the sources, and the exact correlators on the lattice p."""

    def __init__(self, p: CubicParams):
        self.p, self.N, L = p, p.n_sites, p.L
        self.g = CHANNELS["3S1"].coupling(p)/p.a**3
        self.k = 2*np.pi*np.arange(L)/L
        self.e = p.hopping*2*(1 - np.cos(self.k))
        e3 = self.e[:, None, None] + self.e[None, :, None] + self.e[None, None, :]
        self.coordinates = np.array(p.coordinates())
        self.energy, self.wave = np.zeros((L,)*3), np.zeros((L,)*3 + (L,)*3)
        for P in itertools.product(range(L), repeat=3):
            pair = e3 + e3[np.ix_(*[(q - np.arange(L)) % L for q in P])]
            E = self._bound(pair.ravel())
            phi = 1/(pair - E)
            self.energy[P], self.wave[P] = E, phi/np.linalg.norm(phi)

    def _bound(self, pair):
        """The energy below all free energies for which (g/L^3) sum_k 1/(E - e_k) = 1."""
        low, high = pair.min() + 2*self.g, pair.min() - 1e-12
        for _ in range(200):
            mid = (low + high)/2
            if self.g*np.mean(1/(mid - pair)) < 1:
                low = mid
            else:
                high = mid
        return (low + high)/2

    def bra(self, R, t=0.0):
        """x[i, m] of <0| D(R)(t) with the site i of the proton and m of the neutron."""
        L = self.p.L
        return self._pair(np.exp(-1j*self.energy*t)*np.exp(-2j*np.pi*sum(np.indices((L,)*3)[i]*R[i] for i in range(3))/L)/L**1.5)

    def momentum_bra(self, P, t=0.0):
        """The same for the bound state D_P with the total momentum 2 pi P/(L a)."""
        weight = np.zeros((self.p.L,)*3, complex)
        weight[tuple(np.array(P) % self.p.L)] = np.exp(-1j*self.energy[tuple(np.array(P) % self.p.L)]*t)
        return self._pair(weight)

    def _pair(self, weight):
        """The matrix x[i, m] of sum_P weight[P] <0| D_P."""
        L, N = self.p.L, self.N
        # the momenta of the proton and the neutron are k and P - k
        full = np.zeros((L,)*6, complex)
        k = np.indices((L,)*6)
        full[k[3], k[4], k[5], (k[0] - k[3]) % L, (k[1] - k[4]) % L, (k[2] - k[5]) % L] = weight[k[0], k[1], k[2]]*self.wave
        return (np.fft.ifftn(full)*L**3).reshape(N, N)

    def shift(self, x, R):
        """The matrix x of a pair translated by R."""
        s = self._sites(-np.array(R))
        return x[np.ix_(s, s)]

    def _sites(self, R):
        c = (self.coordinates + np.array(R)) % self.p.L
        return (c[:, 0]*self.p.L + c[:, 1])*self.p.L + c[:, 2]

    def distances(self):
        """|R| in fm for all R with the shortest periodic image."""
        c = np.minimum(self.coordinates, self.p.L - self.coordinates)
        return self.p.a*np.sqrt((c**2).sum(axis=1))

    def orbits(self):
        """One R of each set that is related by the symmetries of the cube, and the number of its elements."""
        c = np.minimum(self.coordinates, self.p.L - self.coordinates)
        reps, count = np.unique(np.sort(c, axis=1), axis=0, return_counts=True)
        return [(tuple(int(q) for q in r), int(n)) for r, n in zip(reps, count)]

    def source(self, F):
        """Amplitudes S[i, j, m, n] of the state of two protons at i, j and two neutrons at m, n for O^dag = sum_{R1, R2} F(R1 - R2) D^dag(R1) D^dag(R2)."""
        N, x0 = self.N, self.bra((0, 0, 0)).real
        x = np.array([self.shift(x0, R) for R in self.coordinates]).reshape(N, -1)
        mixed = np.array([F[self._sites(-R)] for R in self.coordinates]) @ x       # sum_R2 F(R1 - R2) D(R2)
        s = (x.T @ mixed).reshape((N,)*4).transpose(0, 2, 1, 3)
        s = s - s.transpose(1, 0, 2, 3)
        return s - s.transpose(0, 1, 3, 2)

    def exact(self, source, times, steps):
        """Exact correlator of the source at uniform times with steps fourth order split steps between two times, relative to t = 0.

        The total momentum is zero, so that the first proton is kept at the origin and the momenta of the other nucleons determine that of the first one.
        """
        L, N = self.p.L, self.N
        psi = source[0].astype(complex).reshape((L,)*9)
        e = lambda *k: sum(self.e[q % L] for q in k)
        k = np.ogrid[tuple(slice(L) for _ in range(9))]
        kinetic = e(*k) + e(*(k[i] + k[i + 3] + k[i + 6] for i in range(3)))
        i, j, m = np.ogrid[:N, :N, :N]                  # the second proton and the two neutrons
        contact = self.g*((j == 0)*1.0 + (m == 0) + (j == i) + (m == i)).reshape((L,)*9)
        dt = (times[1] - times[0])/steps
        z = 1/(2 - 2**(1/3))
        factors = [(np.exp(-1j*contact*dt*w/2), np.exp(-1j*kinetic*dt*w)) for w in (z, 1 - 2*z)]
        out, first = [np.vdot(source[0], psi)], psi.conj().copy()
        for _ in times[1:]:
            for _ in range(steps):
                for q in (0, 1, 0):
                    v, u = factors[q]
                    psi = v*np.fft.ifftn(u*np.fft.fftn(v*psi))
            out.append(np.sum(first*psi))
        return np.array(out)/out[0]

    def disconnected(self, F, times):
        """The part of <0| O(t) O^dag |0> in which the two deuterons do not interact and exchange no nucleons, in the norm and with the sign of value."""
        w = np.abs(np.fft.fftn(F.reshape((self.p.L,)*3)))**2/self.N
        return -2*np.exp(-2j*np.multiply.outer(times, self.energy)).reshape(len(times), -1) @ w.ravel()

    def norm(self, F, source):
        """<0| O O^dag |0> at t = 0 with O at a fixed place, in the norm of value."""
        x = self.bra((0, 0, 0))
        return sum(n*F[self.p.site(R)]*value(x, self.shift(x, R), None, source) for R, n in self.orbits()).real


class PairField:
    """The evolution of one pair operator with the rank 2 or 3."""

    def __init__(self, deuterons, dt, dtype=complex):
        self.D, self.dt, self.g, self.N, self.dtype = deuterons, dt, deuterons.g, deuterons.N, dtype
        k, L = deuterons.k, deuterons.p.L
        w = np.exp(1j*np.outer(np.arange(L), k))/np.sqrt(L)
        self.u = ((w*np.exp(-1j*deuterons.e*dt/2)) @ w.conj().T).astype(dtype)

    def _leg(self, u, x):
        """Multiply the first index, which is a site, with u in each direction and move it to the end."""
        for _ in range(3):
            x = x.reshape(self.D.p.L, -1).T @ u
        return x

    def free(self, x, y):
        shape = x.shape
        for _ in range(2):
            x = self._leg(self.u, x).reshape(shape)
        if y is not None:
            shape = y.shape
            for u in (self.u.conj(), self.u, self.u, self.u):
                y = self._leg(u, y).reshape(self.N, -1)
            y = y.reshape(shape)
        return x, y

    def contraction(self, y, rho):
        w = np.einsum("lo,loim->im", rho, y, optimize=True)
        return w + w.T

    def _lead(self, x, out):
        """Add i g (x[i, k] delta_{j k m} - x[j, k] delta_{i k m}) to out[k, i, j, m]."""
        s = np.arange(self.N)
        out[s, :, s, s] += 1j*self.g*x.T
        out[s, s, :, s] -= 1j*self.g*x.T

    def derivative(self, x, y, rho):
        """The derivative from the interaction. rho is the density of each species in the other pair, or None."""
        g, s = self.g, np.arange(self.N)
        dx = np.zeros_like(x)
        dx[s, s] = -1j*g*x[s, s]
        if y is None:               # rank 2
            if rho is not None:
                z = np.zeros((self.N,)*4, self.dtype)
                self._lead(x, z)
                dx += self.contraction(z, rho)
            return dx, None
        dy = np.zeros_like(y)
        a = -1j*g*y[:, s, :, s]                         # [s, k, j], the pair (i, m) at one site s
        dy[:, s, :, s] += a
        dy[:, :, s, s] -= a.transpose(1, 2, 0)
        self._lead(x, dy)
        if rho is None:
            return dx, dy
        n = (g*rho[s, s].real).astype(y.real.dtype)
        w = y*(n[:, None, None, None] - n[None, :, None, None] - n[None, None, :, None] - n)
        w *= 1j
        # the pair (i, m) is scattered into states that are occupied by the other pair
        b = np.einsum("sa,kajs->skj", rho, y, optimize=True) + np.einsum("sb,ksjb->skj", rho, y, optimize=True)
        half = 1j*g*b
        w[:, s, :, s] += half
        w[:, :, s, s] -= half.transpose(1, 2, 0)
        # exchange of the c^dag with the other pair
        c = np.einsum("kb,kbjm->bjm", rho, y, optimize=True) - np.einsum("bp,bpjm->bjm", rho, y, optimize=True)
        c = -1j*g*c.transpose(0, 2, 1)
        w[s, s] += c
        w[s, :, s] -= c
        q = np.einsum("kb,kijb->bij", rho, y, optimize=True) - np.einsum("bp,bijp->bij", rho, y, optimize=True)
        w[s, :, :, s] += 1j*g*q
        self._lead(self.contraction(y, rho), w)
        return dx - self.contraction(w, rho)/2, dy + w

    def step(self, x, y, densities):
        """One step for the densities at the start, the center, and the end of the step."""
        h = self.dt
        add = lambda a, b, z: (a[0] + z*b[0], None if a[1] is None else a[1] + z*b[1])
        k1 = self.free(*self.derivative(x, y, densities[0]))
        y0 = self.free(x, y)
        total = add(y0, k1, h/6)
        k2 = self.derivative(*add(y0, k1, h/2), densities[1])
        total = add(total, k2, h/3)
        k3 = self.derivative(*add(y0, k2, h/2), densities[1])
        total = add(total, k3, h/3)
        k4 = self.derivative(*self.free(*add(y0, k3, h)), densities[2])
        return add(self.free(*total), k4, h/6)

    def contribution(self, R, source, rank, field, n_steps, every=1):
        """<0| D(0)(t) D(R)(t) S for the amplitudes S of TwoDeuterons.source at the times k every dt."""
        return self.product(lambda t: self.D.bra((0, 0, 0), t), lambda t: self.D.bra(R, t), source, rank, field, n_steps, every)

    def product(self, first, second, source, rank, field, n_steps, every=1):
        """<0| A(t) B(t) S, where first(t) and second(t) are the matrices x[i, m] of <0| A(t) and <0| B(t)."""
        if rank not in (2, 3) or field not in FIELDS:
            raise ValueError(f"rank has to be 2 or 3, and field one of {FIELDS}")
        out = []

        def density(other, t):
            x = other(t)
            return (x @ x.conj().T/np.sum(np.abs(x)**2)).astype(self.dtype)

        zero = lambda: np.zeros((self.N,)*4, self.dtype) if rank == 3 else None
        start = lambda pair: [pair(0.0).astype(self.dtype), zero()]
        same = first is second          # both operators are then evolved in the same way
        jobs = [[first, *start(second)]] + ([[second, *start(first)]] if field == "both" and not same else [])
        rho = [density(job[0], 0.0) if field != "none" else None for job in jobs]
        for i in range(n_steps + 1):
            if i % every == 0:
                a = jobs[-1][1] if field == "both" else first(i*self.dt)
                out.append(value(a, jobs[0][1], jobs[0][2], source))
            if i == n_steps:
                return np.array(out)
            for q, job in enumerate(jobs):
                d = [None]*3
                if field != "none":
                    d = [rho[q], density(job[0], (i + 0.5)*self.dt), density(job[0], (i + 1)*self.dt)]
                job[1], job[2] = self.step(job[1], job[2], d)
                rho[q] = d[2]


def value(a, x, y, source):
    """<0| A B S for the bra a of A and the coefficients x and y of B."""
    z = -np.einsum("ijmn,im->jn", source, x, optimize=True)
    if y is not None:
        z = z + np.tensordot(y, source, axes=((1, 2, 3), (0, 1, 2)))
    return np.sum(a*z)


def correlator(deuterons, F, rank, field, dt, n_steps, every=1, source=None, map=map, relative=True, dtype=complex):
    """The correlator, relative to t = 0 or in the norm of value, for the function F(R) of all sites, which has the symmetry of the cube."""
    source = deuterons.source(F) if source is None else source
    E = PairField(deuterons, dt, dtype)
    source = source.astype(E.u.real.dtype)
    jobs = [(R, n*F[deuterons.p.site(R)]) for R, n in deuterons.orbits()]
    total = sum(w*c for (_, w), c in zip(jobs, map(lambda job: E.contribution(job[0], source, rank, field, n_steps, every), jobs)))
    return total/total[0] if relative else total


def momentum_correlator(deuterons, P, rank, field, dt, n_steps, every=1, dtype=complex):
    """The correlator of D_P D_(-P) relative to t = 0 with the field of deuterons with a definite momentum, whose density is uniform."""
    D = deuterons
    first, second = (lambda t: D.momentum_bra(P, t)), (lambda t: D.momentum_bra([-q for q in P], t))
    if not np.any(np.array(P)):
        second = first
    F = np.cos(2*np.pi*D.coordinates @ np.array(P)/D.p.L)
    c = PairField(D, dt, dtype).product(first, second, D.source(F).astype(np.zeros(1, dtype).real.dtype), rank, field, n_steps, every)
    return c/c[0]
