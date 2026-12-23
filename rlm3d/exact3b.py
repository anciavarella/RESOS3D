"""Exact reference for three nucleons with contact interactions and total orbital angular momentum zero.

The amplitudes are Psi[n1, n2, n3, t, s], where t labels the allowed (l1, l2, l3) with even parity and s
labels the state of spin and isospin. The state of the three orbital angular momenta with total angular
momentum zero is given by the 3j symbol, and it is symmetric under permutations for even parity. A
permutation of the nucleons therefore only permutes the labels. The pair of two nucleons has the angular
momentum of the third one, so every pair interaction is diagonal in the third nucleon.

doublet  S = T = 1/2 with the four states (S_12, T_12).
quartet  S = 3/2 and T = 1/2 with the two states T_12.

All amplitudes are stored, although only the antisymmetric states are physical. The Hamiltonian is applied
without a stored matrix, and the antisymmetric part is taken after every application.
"""
import math

import numpy as np
from numba import njit, prange
from scipy.sparse.linalg import LinearOperator, eigsh, minres

from .angular import cg, w3j
from .basis import HBARC

# Matrices in the space of the spin (or isospin) of the pair (12), equal to 0 or 1, for total spin 1/2.
SWAP_12 = np.diag([-1.0, 1.0])
SWAP_23 = np.array([[0.5, math.sqrt(0.75)], [math.sqrt(0.75), -0.5]])
CYCLE = SWAP_12 @ SWAP_23


def triples(l_max):
    """The allowed (l1, l2, l3) with total angular momentum zero and even parity."""
    return np.array([(a, b, c) for a in range(l_max + 1) for b in range(l_max + 1)
                     for c in range(abs(a - b), min(a + b, l_max) + 1) if (a + b + c) % 2 == 0])


@njit(parallel=True, cache=True)
def _apply(X, Y, diag_n, diag_l, r, hop, rows, cols, vals, trap, offset, member, g, contact, vecs,
           point, three, n_pairs):
    """Y = H X. The arrays rows, cols, and vals contain the pair penalty of each of the three pairs.

    The contact interaction acts in the first n_pairs pairs."""
    N, nt, ns = X.shape[0], X.shape[3], X.shape[4]
    for n1 in prange(N):
        amp = np.zeros(ns)
        for n2 in range(N):
            for n3 in range(N):
                x, y = X[n1, n2, n3], Y[n1, n2, n3]
                n = (np.int64(n1), np.int64(n2), np.int64(n3))
                for t in range(nt):
                    d = diag_n[n1] + diag_n[n2] + diag_n[n3]
                    d += diag_l[t, 0]/r[n1]**2 + diag_l[t, 1]/r[n2]**2 + diag_l[t, 2]/r[n3]**2
                    for s in range(ns):
                        y[t, s] = d*x[t, s]
                if n1 > 0:
                    y += hop*X[n1 - 1, n2, n3]
                if n1 < N - 1:
                    y += hop*X[n1 + 1, n2, n3]
                if n2 > 0:
                    y += hop*X[n1, n2 - 1, n3]
                if n2 < N - 1:
                    y += hop*X[n1, n2 + 1, n3]
                if n3 > 0:
                    y += hop*X[n1, n2, n3 - 1]
                if n3 < N - 1:
                    y += hop*X[n1, n2, n3 + 1]
                for q in range(3):
                    i, j = n[q], n[(q + 1) % 3]
                    f = trap*r[i]*r[j]
                    if f != 0:
                        for k in range(rows.shape[1]):
                            a, b, v = rows[q, k], cols[q, k], f*vals[q, k]
                            for s in range(ns):
                                y[a, s] += v*x[b, s]
                    if i != j or q >= n_pairs:
                        continue
                    for c in range(offset.shape[0] - 1):        # angular momentum of the pair
                        for e in range(vecs.shape[1]):          # state of spin and isospin of the pair
                            z = 0.0
                            for k in range(offset[c], offset[c + 1]):
                                t = member[q, k]
                                for s in range(ns):
                                    z += g[k]*vecs[q, e, s]*x[t, s]
                            z *= contact[e, c, i]
                            for k in range(offset[c], offset[c + 1]):
                                t = member[q, k]
                                for s in range(ns):
                                    y[t, s] += z*g[k]*vecs[q, e, s]
                if n1 == n2 and n2 == n3 and three[n1] != 0:
                    z = 0.0
                    for t in range(nt):
                        for s in range(ns):
                            z += point[t, s]*x[t, s]
                    z *= three[n1]
                    for t in range(nt):
                        for s in range(ns):
                            y[t, s] += z*point[t, s]


@njit(parallel=True, cache=True)
def _antisymmetrize(X, Y, perm_t, spin):
    """Y = sum over the six permutations of sign times the permuted X, divided by six."""
    N, nt, ns = X.shape[0], X.shape[3], X.shape[4]
    for n1 in prange(N):
        for n2 in range(N):
            for n3 in range(N):
                views = (X[n1, n2, n3], X[n2, n1, n3], X[n1, n3, n2], X[n3, n2, n1], X[n2, n3, n1],
                         X[n3, n1, n2])
                y = Y[n1, n2, n3]
                y[:] = 0
                for q in range(6):
                    x = views[q]
                    for t in range(nt):
                        u = perm_t[q, t]
                        for s in range(ns):
                            for v in range(ns):
                                y[t, s] += spin[q, s, v]*x[u, v]


class ThreeNucleons:
    """Three nucleons in the parameters p (with n_nucleons = 3) and the channel doublet or quartet.

    d_3 is the three-body coupling in MeV fm^6 of H_3 = D(r) times the projector on three nucleons at one
    point. It is a number or an array over the radii, and it acts only in the doublet channel. If allowed is given,
    it is an array with the index (radius, l), and only the states with allowed angular momenta of all nucleons are
    included (allowed in pair_coupling.py).
    """

    PERMUTATIONS = ((0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1))

    def __init__(self, p, channel, d_3=0.0, allowed=None):
        if p.n_nucleons != 3 or p.r_0 is not None:
            raise ValueError("three nucleons without one pion exchange are required")
        self.p, self.channel = p, channel
        self.t = T = triples(p.l_max)
        N, nt = p.n_r, len(T)
        self.r = r = p.a*np.arange(1, N + 1)
        index = {tuple(x): i for i, x in enumerate(T)}
        kin = HBARC**2/(2*p.m_n)
        self.trap = p.m_n*p.omega**2/(2*3*HBARC**2)
        self.diag_n = 2*kin/p.a**2 + self.trap*r**2
        self.diag_l = kin*T*(T + 1.0)
        self.hop = -kin/p.a**2
        # r_i . r_j of the pair with the angular momentum of the third nucleon
        rows, cols, vals = [], [], []
        for i, (a, b, c) in enumerate(T.tolist()):      # cg requires integers of Python
            for x in (a - 1, a + 1):
                for y in (b - 1, b + 1):
                    j = index.get((x, y, c))
                    if j is not None:
                        rows.append(i)
                        cols.append(j)
                        vals.append(self._cosine(a, b, x, y, c))
        third = [np.array([index[tuple(np.roll(T[i], q))] for i in range(nt)]) for q in range(3)]
        self.rows = np.array([third[q][rows] for q in range(3)], np.int64).reshape(3, -1)
        self.cols = np.array([third[q][cols] for q in range(3)], np.int64).reshape(3, -1)
        self.vals = np.array([vals]*3, float).reshape(3, -1)
        # contact interaction of the pair, which has rank one for each angular momentum of the pair
        by = np.argsort(T[:, 2], kind="stable")
        self.offset = np.searchsorted(T[by, 2], np.arange(p.l_max + 2))
        self.member = np.array([third[q][by] for q in range(3)])
        self.g = np.array([math.sqrt((2*a + 1)*(2*b + 1)/(2*c + 1))*cg(a, 0, b, 0, c, 0) for a, b, c in T[by].tolist()])
        s, t = np.broadcast_to(p.c_s, N), np.broadcast_to(p.c_t, N)
        strength = 1/(4*np.pi*p.a*r**2)
        if channel == "doublet":
            swap12, swap23, cyc = (np.kron(x, x) for x in (SWAP_12, SWAP_23, CYCLE))
            pair = np.eye(4)[[2, 1]]            # 3S1 and 1S0
            c = [s + t, s - 3*t]
            anti = np.array([0, 1.0, -1.0, 0])/math.sqrt(2)
        elif channel == "quartet":
            swap12, swap23, cyc = SWAP_12, SWAP_23, CYCLE
            pair = np.eye(2)[[0]]
            c = [s + t]
            anti = np.zeros(2)
        else:
            raise ValueError(f"unknown channel {channel}")
        self.strength = strength
        self.set_contact(c)
        self.ns = len(swap12)
        self.vecs = np.array([pair, pair @ cyc.T, pair @ cyc])     # pairs (12), (23), and (31)
        # three nucleons at one point
        v = np.array([math.sqrt(np.prod(2.0*x + 1))*w3j(*(int(q) for q in x), 0, 0, 0) for x in T])
        self.point = np.outer(v, anti)/(4*np.pi)
        self.point_strength = 1/(p.a**2*r**4)
        self.set_three_body(d_3)
        self.perm_t = np.array([[index[tuple(x[list(q)])] for x in T] for q in self.PERMUTATIONS])
        one = np.eye(self.ns)
        self.spin = np.array([one, -swap12, -swap23, -swap12 @ swap23 @ swap12, swap12 @ swap23,
                              swap23 @ swap12])/6
        self.shape = (N, N, N, nt, self.ns)
        self.dim = int(np.prod(self.shape))
        self.mask = None
        if allowed is not None and not np.all(allowed):
            m = [np.asarray(allowed)[:, T[:, i]] for i in range(3)]
            self.mask = (m[0][:, None, None] & m[1][None, :, None] & m[2][None, None, :])[..., None]

    @staticmethod
    def _cosine(l1, l2, k1, k2, L):
        """Matrix element of r1hat . r2hat between (l1 l2) L and (k1 k2) L."""
        x = 0.0                 # evaluated for the component M = 0
        for m in range(-min(l1, l2), min(l1, l2) + 1):
            for mu in (-1, 0, 1):
                q = m - mu
                if abs(q) <= min(k1, k2):
                    x += (cg(l1, m, l2, -m, L, 0)*cg(k1, q, k2, -q, L, 0)*(-1)**mu
                          * cg(k1, q, 1, mu, l1, m)*cg(k2, -q, 1, -mu, l2, -m))
        return x*(math.sqrt((2*k1 + 1)*(2*k2 + 1)/((2*l1 + 1)*(2*l2 + 1)))
                  * cg(k1, 0, 1, 0, l1, 0)*cg(k2, 0, 1, 0, l2, 0))

    def set_contact(self, c):
        """Couplings in MeV fm^3 of the pairs 3S1 and 1S0 (3S1 only in the quartet channel).

        Each coupling is an array over the radii, or an array with the index (L, radius) for a coupling that
        depends on the angular momentum L of the pair about the origin.
        """
        shape = (self.p.l_max + 1, self.p.n_r)
        self.contact = np.array([np.broadcast_to(x, shape)*self.strength for x in c])

    def set_three_body(self, d_3):
        self.d_3 = np.broadcast_to(np.asarray(d_3, float), self.r.shape)
        self.three = self.d_3*self.point_strength if self.channel == "doublet" else 0*self.r

    def apply(self, x, n_pairs=3):
        """H x in MeV for an array or a vector of all amplitudes.

        With n_pairs = 1 only the nucleons 1 and 2 interact, and the penalty acts on all three.
        """
        X, Y = np.ascontiguousarray(x, float).reshape(self.shape), np.empty(self.shape)
        if self.mask is not None:
            X = X*self.mask
        _apply(X, Y, self.diag_n, self.diag_l, self.r, self.hop, self.rows, self.cols, self.vals, 2*self.trap,
               self.offset, self.member, self.g, self.contact, self.vecs, self.point,
               self.three, n_pairs)
        if self.mask is not None:
            Y *= self.mask
        return Y.reshape(np.shape(x))

    def diagonal(self):
        """Diagonal of the one-body terms in MeV as a vector, for the preconditioning of linear equations."""
        d, c = self.diag_n, self.diag_l/self.r[:, None, None]**2
        out = (d[:, None, None, None] + d[None, :, None, None] + d[None, None, :, None]
               + c[:, None, None, :, 0] + c[None, :, None, :, 1] + c[None, None, :, :, 2])
        return np.repeat(out[..., None], self.ns, axis=-1).ravel()

    def antisymmetrize(self, x):
        """The antisymmetric part of x with the allowed angular momenta."""
        X, Y = np.ascontiguousarray(x, float).reshape(self.shape), np.empty(self.shape)
        _antisymmetrize(X, Y, self.perm_t, self.spin)
        if self.mask is not None:
            Y *= self.mask
        return Y.reshape(np.shape(x))

    # states and observables ------------------------------------------------------------------------

    def point_state(self, values):
        """Three nucleons at one point with the amplitude values(r_n), in the doublet channel."""
        x = np.zeros(self.shape)
        for n in range(self.p.n_r):
            x[n, n, n] = values[n]*self.point
        return (x if self.mask is None else x*self.mask).ravel()

    def at_point(self, x):
        X = x.reshape(self.shape)
        return np.array([np.sum(self.point*X[n, n, n]) for n in range(self.p.n_r)])

    def start(self, width=2.0):
        """An antisymmetric state with a Gaussian extent, as the first vector of the iterations."""
        f = self.r*np.exp(-self.r**2/(2*width**2))
        rng = np.random.default_rng(0)
        s = np.exp(-0.7*self.t.sum(axis=1))[:, None]*rng.normal(size=(len(self.t), self.ns))
        x = np.einsum('i,j,k,ts->ijkts', f, f*self.r, f*self.r**2, s)
        x = self.antisymmetrize(x).ravel()
        return x/np.linalg.norm(x)

    def lowest(self, k=1, v0=None, tol=1e-7, ncv=None):
        """The k lowest levels in MeV, without the energy 3 omega/2, and their states."""

        def matvec(v):      # states that are not antisymmetric are moved to a high energy
            v = v.ravel()
            return self.antisymmetrize(self.apply(v)) + 1e3*(v - self.antisymmetrize(v))
        op = LinearOperator((self.dim,)*2, matvec=matvec, dtype=float)
        e, u = eigsh(op, k=k, which='SA', v0=self.start() if v0 is None else self.antisymmetrize(v0),
                     tol=tol, ncv=ncv or max(24, 4*k), maxiter=5000)
        i = np.argsort(e)
        return e[i] - 1.5*self.p.omega, u[:, i]

    def center_of_mass(self, x):
        """Expectation value of R^2 in fm^2, which is 3 b^2/2 in the ground state."""
        X = x.reshape(self.shape)
        dens = np.sum(X**2, axis=(3, 4))
        r2 = sum(np.tensordot(dens.sum(axis=tuple({0, 1, 2} - {i})), self.r**2, 1) for i in range(3))
        cross = 0.0
        for q, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            f = np.ones(3, int), np.ones(3, int)
            f[0][i], f[1][j] = -1, -1
            w = self.r.reshape(f[0])*self.r.reshape(f[1])
            for a, b, v in zip(self.rows[q], self.cols[q], self.vals[q]):
                cross += 2*v*np.sum(w*np.einsum('ijks,ijks->ijk', X[:, :, :, a], X[:, :, :, b]))
        return (r2 + cross)/9/np.sum(dens), r2/np.sum(dens)

    def observables(self, x):
        """Penalty divided by 3 omega/4, and the root mean square distance from the center of mass."""
        R2, r2 = self.center_of_mass(x)
        b2 = HBARC**2/(3*self.p.m_n*self.p.omega)
        return R2/(1.5*b2), math.sqrt(max(r2/3 - R2, 0))

    # tuning of the three-body interaction ------------------------------------------------------------

    def profile_at(self, energy, wavefunction, rtol=1e-6, maxiter=8000):
        """The profile D(r_n) for which three nucleons have a state at the absolute energy with this wavefunction.

        The wavefunction is that of the center of mass at the radii, and the energy is below all levels for D = 0 or in a gap.
        The amplitude of the point state |r_n> is the wavefunction divided by r_n, since the integral over the shell gives a r_n^2 and
        the three modes give (r_n sqrt(a))^-3. (This factor was missing before Stage 11.)
        """
        self.set_three_body(0.0)
        weight = wavefunction/self.r
        rhs = self.point_state(weight)
        op = LinearOperator((self.dim,)*2, dtype=float,
                            matvec=lambda v: energy*v.ravel() - self.antisymmetrize(self.apply(v.ravel())))
        x, _ = minres(op, rhs, rtol=rtol, maxiter=maxiter)
        if np.linalg.norm(op @ x - rhs) > 1e2*rtol*np.linalg.norm(rhs):
            raise RuntimeError("the linear equation of the profile did not converge")
        return weight/(self.point_strength*self.at_point(x))

    def scale_profile(self, profile, energy, tol=1e-3):
        """The number that multiplies the profile such that the lowest level is at the energy, and the lowest state."""
        scale, v = 1.0, None
        for _ in range(30):
            self.set_three_body(scale*profile)
            e, u = self.lowest(v0=v, tol=1e-6)
            v = u[:, 0]
            if abs(e[0] - energy) < tol:
                return scale, v
            slope = np.sum(profile*self.point_strength*self.at_point(v)**2)
            scale += np.clip((energy - e[0])/slope, -0.3*scale, 0.5*scale)
        raise RuntimeError("the factor of the three-body coupling did not converge")

    def tune_constant(self, energy, guess=None, tol=1e-4):
        """The constant D for which the lowest level is at the given energy, with the state.

        The level is an increasing function of D. Newton steps with the derivative from the state are used.
        """
        self.set_three_body(0.0)
        e, u = self.lowest()
        d = 0.0
        if guess is not None:
            d = guess
            self.set_three_body(d)
            e, u = self.lowest(v0=u[:, 0])
        for _ in range(60):
            if abs(e[0] - energy) < tol:
                return d, e[0], u[:, 0]
            slope = np.sum(self.point_strength*self.at_point(u[:, 0])**2)
            step = (energy - e[0])/slope
            if d + step > 1.5*d + 400 and step > 0:     # the level is a concave function of D
                step = 0.5*d + 400
            d += step
            self.set_three_body(d)
            e, u = self.lowest(v0=u[:, 0])
        raise RuntimeError("the three-body coupling did not converge")

    def tune_profile(self, energy, floor=1e-3, rtol=1e-7, maxiter=20000, positive=True, tol=1e-4):
        """The profile D(r_n) for which the 0s state of the center of mass is a bound state at the energy.

        The condition is (1/D(r) - I_3) phi_0s/r = 0 at every radius (see profile_at for the factor 1/r), where I_3 is the loop of three nucleons at one
        point for D = 0 at the energy of the bound state. At large radii the last value is used. The level at
        this energy is not necessarily the lowest one, which has to be tested.

        A negative D(r) at radii where phi_0s is small binds three nucleons at these radii. If positive is
        True, the condition is used only up to the radius before the first negative value, and the profile
        is multiplied by one number such that the lowest level is at the energy. The results are the
        profile, the relative residual of the linear equation, and this number.
        """
        b2 = HBARC**2/(3*self.p.m_n*self.p.omega)
        phi = np.exp(-self.r**2/(2*b2))
        self.set_three_body(0.0)
        E = energy + 1.5*self.p.omega
        weight = phi/self.r
        rhs = self.point_state(weight)
        op = LinearOperator((self.dim,)*2, dtype=float,
                            matvec=lambda v: E*v.ravel() - self.antisymmetrize(self.apply(v.ravel())))
        x, _ = minres(op, rhs, rtol=rtol, maxiter=maxiter)
        residual = np.linalg.norm(op @ x - rhs)/np.linalg.norm(rhs)
        loop = self.point_strength*self.at_point(x)
        last = np.flatnonzero(phi >= floor*phi.max())[-1]
        negative = np.flatnonzero(loop[:last + 1] <= 0)
        if positive and len(negative):
            if negative[0] == 0:
                raise ValueError("D is negative at the first radius, so l_max/r_1 is above the pole of the coupling")
            last = negative[0] - 1
        y = loop[:last + 1]/weight[:last + 1]
        self.set_three_body(1/np.concatenate([y, np.full(self.p.n_r - last - 1, y[-1])]))
        if not positive:
            return self.d_3, residual, 1.0
        profile, scale, v = self.d_3, 1.0, None
        for _ in range(30):
            e, u = self.lowest(v0=v, tol=1e-6)
            v = u[:, 0]
            if abs(e[0] - energy) < tol:
                return self.d_3, residual, scale
            slope = np.sum(profile*self.point_strength*self.at_point(v)**2)
            scale += np.clip((energy - e[0])/slope, -0.3*scale, 0.5*scale)
            self.set_three_body(scale*profile)
        raise RuntimeError("the factor of the three-body coupling did not converge")
