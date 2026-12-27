"""Densities of one and two nucleons for a product of pair functions from sampled positions, for the expectation values of probe_cubic.py.

The state is psi(x) = prod_{i < j} F(x_i, x_j) for nucleons that are different or symmetric in their positions (jastrow_state in alpha_cubic.py). Positions x are sampled from psi^2 with single-nucleon moves of the Metropolis
algorithm, and the state is not stored. For an operator X = Theta^dag or J the required tensors are averages over the samples of

    one[k, k'] = sum_i delta(k, x_i) (X psi)(x with x_i -> k')/psi(x),
    two[k, l, k', l'] = sum_{i != j} delta(k, x_i) delta(l, x_j) (X psi)(x with x_i -> k', x_j -> l')/psi(x).

The state is divided into parts with the nucleus at the site R with the weights w_R(x) of NucleusResponse. Since the weights are positive with the sum one, the site R is sampled with the probability w_R(x), and the positions are
translated by -R. This gives the part with the nucleus at the origin without a change of the weights of the samples.

All times of the correlator use the same samples, so that the statistical errors at different times are correlated.
"""
from itertools import permutations, product

import numpy as np
from numba import njit

from .probe_cubic import COMPONENTS, Expectation


@njit(cache=True)
def _move(x, F, n):
    """n single-nucleon moves to a random site. Return the number of accepted moves."""
    A, N = len(x), F.shape[0]
    accepted = 0
    for _ in range(n):
        i, y = np.random.randint(A), np.random.randint(N)
        r = 1.0
        for j in range(A):
            if j != i:
                r *= F[y, x[j]]/F[x[i], x[j]]
        if np.random.random() < r*r:
            x[i] = y
            accepted += 1
    return accepted


@njit(cache=True)
def _sample(F, G, shift, A, samples, thermal, between, seed):
    """Positions with the nucleus at the origin, as an array (sample, nucleon), and the rate of accepted moves. shift[R, x] is the site of x - R, and G[x] the Gaussian function."""
    np.random.seed(seed)
    N = F.shape[0]
    x = np.random.randint(0, N, A)
    _move(x, F, thermal)
    out, w = np.zeros((samples, A), np.int64), np.zeros(N)
    accepted = 0
    for s in range(samples):
        accepted += _move(x, F, between)
        for R in range(N):
            w[R] = 1.0
            for i in range(A):
                w[R] *= G[shift[R, x[i]]]
        u, R = np.random.random()*w.sum(), 0
        c = w[0]
        while c < u and R < N - 1:
            R += 1
            c += w[R]
        for i in range(A):
            out[s, i] = shift[R, x[i]]
    return out, accepted/(samples*between)


@njit(cache=True)
def _density(positions, F, G, shift):
    """sum_i delta(k, x_i) w_0(x') psi(x')/psi(x) for x' = x with x_i -> k', which is proportional to the density of the part of the state at the origin."""
    N, A = F.shape[0], positions.shape[1]
    out = np.zeros((N, N))
    rest = np.zeros(N)
    for x in positions:
        for i in range(A):
            for R in range(N):
                rest[R] = 1.0
                for j in range(A):
                    if j != i:
                        rest[R] *= G[shift[R, x[j]]]
            for y in range(N):
                r = 1.0
                for j in range(A):
                    if j != i:
                        r *= F[y, x[j]]/F[x[i], x[j]]
                total = 0.0
                for R in range(N):
                    total += rest[R]*G[shift[R, y]]
                out[x[i], y] += r*rest[0]*G[y]/total
    return out


@njit(cache=True)
def _tensors(positions, F, e, hop, amp, one, two, one_J, two_J, pairs):
    """Add the sums for Theta^dag = sum e[x] n_x and for J, whose elements are amp[x, m] at the sites hop[x, m]. If pairs is False only the terms with one nucleon are computed."""
    N, A, H = F.shape[0], positions.shape[1], hop.shape[1]
    a, b, q, z = np.zeros(N), np.zeros(N), np.zeros((N, N)), np.zeros((N, N), np.complex128)
    for x in positions:
        for i in range(A):
            norm, phase = 1.0, 0j
            for m in range(A):
                if m != i:
                    norm *= F[x[i], x[m]]
                    phase += e[x[m]]
            for y in range(N):
                a[y] = 1.0/norm
                for m in range(A):
                    if m != i:
                        a[y] *= F[y, x[m]]
            for y in range(N):
                one[x[i], y] += a[y]*(e[y] + phase)
                v = 0j
                for h in range(H):
                    v += amp[y, h]*a[hop[y, h]]
                    for m in range(A):
                        if m != i:
                            r, n = a[y]*amp[x[m], h]*F[y, hop[x[m], h]]/F[y, x[m]], hop[x[m], h]
                            for k in range(A):
                                if k != i and k != m:
                                    r *= F[n, x[k]]/F[x[m], x[k]]
                            v += r
                one_J[x[i], y] += v
        if not pairs:
            continue
        for i in range(A):
            for j in range(i):
                phase, norm = 0j, F[x[i], x[j]]
                for m in range(A):
                    if m != i and m != j:
                        phase += e[x[m]]
                        norm *= F[x[i], x[m]]*F[x[j], x[m]]
                for y in range(N):
                    a[y] = 1.0
                    for m in range(A):
                        if m != i and m != j:
                            a[y] *= F[y, x[m]]
                for y in range(N):
                    for w in range(N):
                        q[y, w] = a[y]*a[w]*F[y, w]/norm
                z[:] = 0
                for m in range(A):                  # J acts on a nucleon that is not moved
                    if m == i or m == j:
                        continue
                    for h in range(H):
                        n = hop[x[m], h]
                        r = amp[x[m], h]
                        for k in range(A):
                            if k != i and k != j and k != m:
                                r *= F[n, x[k]]/F[x[m], x[k]]
                        for y in range(N):
                            b[y] = F[y, n]/F[y, x[m]]
                        for y in range(N):
                            for w in range(N):
                                z[y, w] += r*b[y]*b[w]*q[y, w]
                for y in range(N):
                    for w in range(N):
                        v = z[y, w]
                        for h in range(H):
                            v += amp[y, h]*q[hop[y, h], w] + amp[w, h]*q[y, hop[w, h]]
                        t = q[y, w]*(e[y] + e[w] + phase)
                        two[x[i], x[j], y, w] += t
                        two[x[j], x[i], w, y] += t
                        two_J[x[i], x[j], y, w] += v
                        two_J[x[j], x[i], w, y] += v


class SampledState:
    """A product of pair functions F[x, y] on the lattice of p for A nucleons, with one nucleon of each component for A = 4."""

    def __init__(self, p, F, A=COMPONENTS, width=2.0):
        self.p, self.F, self.A = p, F, A
        c = np.array(p.coordinates())
        d = np.minimum(c, p.L - c)*p.a
        self.G = np.exp(-(d**2).sum(axis=1)/(2*width**2))
        self.shift = ((c[None] - c[:, None]) % p.L) @ np.array([p.L**2, p.L, 1])

    def sample(self, samples, seed, thermal=2000, between=60):
        """Positions with the nucleus at the origin, and the rate of accepted moves."""
        return _sample(self.F, self.G, self.shift, self.A, samples, thermal, between, seed)

    def density(self, positions):
        """The density of one component for the part of the state at the origin with the trace A/4, averaged over the symmetries of the cube."""
        rho = _density(positions, self.F, self.G, self.shift)
        c, L = np.array(self.p.coordinates()), self.p.L
        total = np.zeros_like(rho)
        for order in permutations(range(3)):
            for sign in product((1, -1), repeat=3):
                s = ((c[:, order]*np.array(sign)) % L) @ np.array([L*L, L, 1])
                total += rho[np.ix_(s, s)]
        total = (total + total.T)/2
        return total*self.A/COMPONENTS/np.trace(total)

    def expectations(self, positions, e, J, two=True):
        """The Expectation of probe_cubic.py for Theta^dag = diag(e) and for J, from the given positions."""
        N = self.p.n_sites
        count = (np.abs(J) > 1e-14).sum(axis=1).max()
        hop = np.argsort(-np.abs(J), axis=1)[:, :count]
        amp = np.take_along_axis(J, hop, axis=1).astype(complex)
        one, one_J = np.zeros((N, N), complex), np.zeros((N, N), complex)
        shape = (N,)*4 if two else (1,)*4
        pair, pair_J = np.zeros(shape, complex), np.zeros(shape, complex)
        _tensors(positions, self.F, np.asarray(e, complex), hop, amp, one, pair, one_J, pair_J, two)
        n = len(positions)
        return [Expectation(x/n, y/n if two else None) for x, y in ((one, pair), (one_J, pair_J))]
