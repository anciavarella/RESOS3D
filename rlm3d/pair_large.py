"""Pair operators with the rank 2 and a mean field for two deuterons with S = 2 in larger boxes.

The equations are those of PairField in pair_cubic.py with the rank 2. The coefficients of each pair are a matrix x[i, m], and the derivative from the interaction and the field of the density rho of the other pair is

    dx[i, m] = -i g [delta_im x[i, i] + rho[m, m] x[i, m] + rho[i, i] x[m, i] - 2 delta_im (rho x)[i, i]],

which requires N^2 operations in place of the N^4 of the array in pair_cubic.py. The operators D(R) for all distances R are evolved at the same time, since the density of D(0) is the same for all of them, and the density of D(R) is that of D(0)
after a translation.

The overlaps with the states of dd and dpn are computed in the momentum space. With the coefficients a and x of the two pairs and the function h of a deuteron with the momentum -Q, the overlap with a pair of the function u and this deuteron is
sum_k u(k) V_Q(k) with

    V_Q(k) = a[k, Q - k] <h x> + x[k, Q - k] <h a> - sum_k' h(k') {a[k, -Q - k'] x[k', Q - k] + x[k, -Q - k'] a[k', Q - k]},

where <h x> = sum_k h(k) x[k, -Q - k]. V_Q is averaged over the symmetries of the cube, so that one distance R of each set is sufficient.

field   none, second, both as in pair_cubic.py
"""
import numba as nb
import numpy as np

from .dd_channels import cube, deuteron_wave, differences, momentum_orbits, shells
from .dd_wedge import breakup_orbits
from .pair_cubic import FIELDS, PairField, TwoDeuterons


@nb.njit(parallel=True, fastmath=True, cache=True)
def _vectors(a, x, at, xt, wave, orbit, rotate, D, out):
    """out[P, k] += V_Q(g k) for all Q = g P. at and xt are the transposed matrices."""
    N = a.shape[0]
    zero = D[0]
    R = out.shape[0]
    for P in nb.prange(R):
        for Q in range(N):
            if orbit[Q] != P:
                continue
            g, minus = rotate[Q], zero[Q]
            h = np.empty(N)
            for k in range(N):
                h[g[k]] = wave[P, k]                    # the function for Q
            e, f = 0j, 0j
            first, second = np.empty(N), np.empty(N, np.int64)
            for k in range(N):
                second[k] = D[minus, k]                 # -Q - k
                first[k] = h[zero[k]]                   # the function for -Q
                e += first[k]*x[k, second[k]]
                f += first[k]*a[k, second[k]]
            for k in range(N):
                p = g[k]
                q = D[Q, p]                             # Q - p
                s = a[p, q]*e + x[p, q]*f
                # with l = -Q - k' the sum contains a[p, l] x[k', q], and l is used as the second index for k' = -Q - l
                ap, xp, aq, xq = a[p], x[p], at[q], xt[q]
                for l in range(N):
                    m = second[l]
                    s -= first[m]*(ap[l]*xq[m] + xp[l]*aq[m])
                out[P, k] += s


class LargePairs:
    """The correlators of the shells of two deuterons from the pairs D(0) and D(R) for all distances."""

    def __init__(self, p, dt, field="second"):
        if field not in FIELDS:
            raise ValueError(f"the field has to be one of {FIELDS}")
        self.p, self.dt, self.field, self.N = p, dt, field, p.n_sites
        self.D = TwoDeuterons(p)
        self.E = PairField(self.D, dt)
        self.g = self.D.g
        self.orbits = self.D.orbits()
        self.shift = [self.D._sites(-np.array(R)) for R, _ in self.orbits]
        self.shells = shells(p, "dd")
        L = p.L
        images, members = cube(L), momentum_orbits(L)
        self.representatives = [(P[0]*L + P[1])*L + P[2] for P, _ in members]
        self.orbit, self.rotate = np.empty(self.N, np.int64), np.empty((self.N, self.N), np.int64)
        for n, (s, (_, m)) in enumerate(zip(self.representatives, members)):
            self.orbit[m] = n
            for Q in m:
                self.rotate[Q] = images[np.argmax(images[:, s] == Q)]
        self.wave = np.array([deuteron_wave(p, P) for P, _ in members])
        self.size = [len(m) for _, m in members]
        self.position = [self.representatives.index(p.site(s.q)) for s in self.shells]
        self.states = [breakup_orbits(p, P) for P, _ in members]

    def energies(self, breakup=True):
        """The energies of the final states in the order of overlaps."""
        return np.concatenate([[s.energy for s in self.shells]] + ([x[0] for x in self.states] if breakup else []))

    def derivative(self, x, rho):
        """The derivative of the matrices x[R, i, m]. rho is one density, or one for each R."""
        s = np.arange(self.N)
        out = np.zeros_like(x)
        out[:, s, s] = x[:, s, s]
        if rho is not None:
            n = np.diagonal(rho, axis1=-2, axis2=-1).real
            out += n[..., None, :]*x + n[..., :, None]*x.transpose(0, 2, 1)
            out[:, s, s] -= 2*np.einsum("...io,...oi->...i", rho, x)
        return -1j*self.g*out

    def free(self, x):
        return np.array([self.E.free(y, None)[0] for y in x])

    def step(self, x, rho):
        """One step of the fourth order Runge-Kutta method in the interaction picture as in PairField.step."""
        h = self.dt
        k1 = self.free(self.derivative(x, rho[0]))
        y = self.free(x)
        k2 = self.derivative(y + h/2*k1, rho[1])
        k3 = self.derivative(y + h/2*k2, rho[1])
        k4 = self.derivative(self.free(y + h*k3), rho[2])
        return self.free(y + h/6*k1 + h/3*(k2 + k3)) + h/6*k4

    def _density(self, t):
        x = self.D.bra((0, 0, 0), t)
        return x @ x.conj().T/np.sum(np.abs(x)**2)

    def momentum(self, x):
        """The coefficients in the momentum space."""
        L = self.p.L
        return (np.fft.fftn(x.reshape((L,)*6))/self.N).reshape(self.N, self.N)

    def overlaps(self, a, x, breakup=True):
        """The overlaps of <0| A B with the states of dd and dpn."""
        D = differences(self.p.L)
        a, x = self.momentum(a), self.momentum(x)
        V = np.zeros((len(self.size), self.N), complex)
        _vectors(a, x, np.ascontiguousarray(a.T), np.ascontiguousarray(x.T), self.wave, self.orbit, self.rotate, D, V)
        out = [[(self.wave[n] @ V[n])/np.sqrt(2*self.size[n]) for n in self.position]]
        if breakup:
            for v, size, (_, u, label, count) in zip(V, self.size, self.states):
                w = np.bincount(label, v.real) + 1j*np.bincount(label, v.imag)
                out.append((w/np.sqrt(count)) @ u/np.sqrt(size))
        return np.concatenate(out)

    def correlators(self, initial, n_steps, every=1, breakup=True, report=None):
        """C[t, f, i] for the shells with the numbers initial at the times k every dt."""
        c = self.D.coordinates
        members = [c[m] for _, m in momentum_orbits(self.p.L)]
        weights = []                                    # sum_x D^dag(x) D^dag(x + R) in the states of the shells
        for R, n in self.orbits:
            weights.append([n*np.cos(2*np.pi*members[self.position[i]] @ np.array(R)/self.p.L).sum()/np.sqrt(2*self.shells[i].n*self.N)*np.sqrt(self.N) for i in initial])
        weights = np.array(weights)
        x = np.array([self.D.bra(R) for R, _ in self.orbits])
        a = np.array([x[0]]*len(x)) if self.field == "both" else None
        rho, out = self._density(0.0), []
        for k in range(n_steps + 1):
            if k % every == 0:
                first = self.D.bra((0, 0, 0), k*self.dt) if a is None else None
                O = np.array([self.overlaps(first if a is None else a[n], x[n], breakup) for n in range(len(x))])
                out.append(O.T @ weights)
                if report:
                    report(k)
            if k == n_steps:
                return np.array(out)
            d = [rho, self._density((k + 0.5)*self.dt), self._density((k + 1)*self.dt)]
            x = self.step(x, d if self.field != "none" else [None]*3)
            if a is not None:
                a = self.step(a, [np.array([r[np.ix_(s, s)] for s in self.shift]) for r in d])
            rho = d[2]
