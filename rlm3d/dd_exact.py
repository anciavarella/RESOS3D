"""Exact evolution of four nucleons on the cubic lattice for the channels of dd_channels.py (DD_SCATTERING_PLAN.md).

The total momentum is zero, and the first nucleon is kept at the origin. The state is an array with L^9 elements for each component,

S = 2    one component, p up, p up, n up, n up, as in DeuteronPair of dd_cubic.py
S = 0    p up, p down, n up, n down | p up, p up, n down, n down | p down, p down, n up, n up

The matrix of the correlators for real states f and i of the channels is

    C_fi(t) = <f| exp(-i H t) |i> = C_if(t),    C_fi(-t) = C_fi(t)^*.

The normalization and the sign of the states are defined in dd_channels.py. The Lanczos recursion is started from each initial state, and the overlaps of its vectors with all final states are stored. With the matrix T of the
coefficients the correlator is |i| sum_k <f|v_k> [exp(-i T t)]_k0, and the last elements of the vector exp(-i T t) e_0 measure the error of the recursion at the time t. For S = 2 the overlaps with all states of the channels dd and dpn
are computed from the Fourier transform of the vector without the states (Overlaps), if the initial state has the symmetry of the cube.
"""
from dataclasses import dataclass

import numpy as np
import scipy.fft as fft
from scipy.linalg import eigh_tridiagonal

from .cubic import hamiltonian_terms, quantum_number_codes, trotter_terms
from .dd_channels import COMPONENTS, SPIN_COUPLING, breakup_states, deuteron_wave, differences, momentum_orbits, shells
from .prop_numba import NucleonBasis, propagate
from .sources import CHANNELS as PAIR_CHANNELS


@dataclass
class Recursion:
    """The spectral form of the correlators of one initial state, C_f(t) = sum_n weights[f, n] exp(-i energies[n] t)."""
    norm: float
    alpha: np.ndarray
    beta: np.ndarray
    overlaps: np.ndarray        # [step, final state]

    def spectral(self):
        E, u = eigh_tridiagonal(self.alpha, self.beta[:len(self.alpha) - 1])
        return E, np.sqrt(self.norm)*(self.overlaps.T @ u)*u[0]

    def correlator(self, times):
        """C[t, f]."""
        E, w = self.spectral()
        return np.exp(-1j*np.outer(times, E)) @ w.T

    def error(self, t):
        """The magnitude of the last four elements of exp(-i T t) e_0."""
        E, u = eigh_tridiagonal(self.alpha, self.beta[:len(self.alpha) - 1])
        return float(np.abs((u[-4:]*np.exp(-1j*E*t)) @ u[0]).max())


class FourNucleons:
    """The Hamiltonian and the evolution of four nucleons with the spin S on the lattice p."""

    def __init__(self, p, S, workers=1, dtype=float):
        if S not in SPIN_COUPLING:
            raise ValueError("S has to be 0 or 2")
        if S == 2 and p.d_3:
            raise ValueError("the three-body coupling does not contribute for S = 2")
        self.p, self.S, self.workers, self.dtype = p, S, workers, dtype
        self.components = 1 if S == 2 else 3
        L, N = p.L, p.n_sites
        self.g_1, self.g_0 = (PAIR_CHANNELS[c].coupling(p)/p.a**3 for c in ("3S1", "1S0"))
        e = 2*p.hopping*(1 - np.cos(2*np.pi*np.arange(L)/L))
        k = np.ogrid[tuple(slice(L//2 + 1 if i == 8 else L) for i in range(9))]      # momenta of the last axis in the real transform
        self.kinetic = (sum(e[q] for q in k) + sum(e[(k[i] + k[i + 3] + k[i + 6]) % L] for i in range(3))).astype(dtype)
        zero, one = np.arange(N) == 0, np.eye(N, dtype=bool)
        # d[i, j] is one if the nucleons i and j are at one site
        d = {(0, 1): zero[:, None, None], (0, 2): zero[None, :, None], (0, 3): zero[None, None, :], (1, 2): one[:, :, None], (1, 3): one[:, None, :], (2, 3): one[None, :, :]}
        if S == 2:
            self.contact = [self.g_1*(1.0*d[0, 2] + d[0, 3] + d[1, 2] + d[1, 3])]
        else:
            mean = (self.g_1 + self.g_0)/2
            V = self.g_0*(1.0*d[0, 1] + d[2, 3]) + self.g_1*(1.0*d[0, 2] + d[1, 3]) + mean*(1.0*d[0, 3] + d[1, 2])
            for i, j, m in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                V = V + p.d_3/p.a**6*(d[i, j] & d[j, m])
            W = mean*(1.0*d[0, 2] + d[0, 3] + d[1, 2] + d[1, 3])
            self.contact = [V, W]
        self.contact = [x.astype(dtype) for x in self.contact]
        self.D = differences(L)
        self.basis = None

    def apply(self, x, transform=None):
        """The Hamiltonian for x[component, x_2, x_3, x_4]. If transform is a list, the Fourier transforms of the components are appended to it."""
        L, N = self.p.L, self.p.n_sites
        axes, out = tuple(range(9)), np.empty((self.components,) + (N,)*3, self.dtype)
        for n in range(self.components):
            y = fft.rfftn(x[n].reshape((L,)*9), axes=axes, workers=self.workers)
            if transform is not None:
                transform.append(y.copy())
            y *= self.kinetic
            out[n] = fft.irfftn(y, s=(L,)*9, axes=axes, workers=self.workers, overwrite_x=True).reshape((N,)*3)
            out[n] += self.contact[min(n, 1)]*x[n]
        if self.S == 0:
            self._exchange(x, out)
        return out

    def _exchange(self, x, out):
        """The exchange of the spins of a proton and a neutron at one site, with the element h = (g_1 - g_0)/2. A set of nucleons in which the second one is the first of the other component is translated."""
        h, D, N = (self.g_1 - self.g_0)/2, self.D, self.p.n_sites
        A, B, C = x
        i, minus = np.arange(N), D[0]
        u, v = np.ogrid[:N, :N]
        # C from A with the p up and the n down at one site
        out[2][:, :, 0] += h/2*A[:, :, 0]
        out[2][i, :, i] -= h/2*A[minus[u], D[v, u], 0]
        out[2][:, 0, :] -= h/2*A[:, :, 0]
        out[2][i, i, :] += h/2*A[minus[u], D[v, u], 0]
        out[0][:, :, 0] += h/2*(C[:, :, 0] - C[:, 0, :])
        out[0][minus[u], D[v, u], 0] += h/2*(C[i, i, :] - C[i, :, i])
        # B from A with the p down and the n up at one site
        out[1][i, i, :] += h/2*A[i, i, :]
        out[1][:, 0, :] -= h/2*A[minus[u], minus[u], D[v, u]]
        out[1][i, :, i] -= h/2*A[i, i, :]
        out[1][:, :, 0] += h/2*A[minus[u], minus[u], D[v, u]]
        out[0][i, i, :] += h/2*(B[i, i, :] - B[i, :, i])
        out[0][minus[u], minus[u], D[v, u]] += h/2*(B[:, :, 0] - B[:, 0, :])

    def recursion(self, initial, final, steps=None, t_max=None, tol=1e-9, max_steps=3000):
        """The Recursion of the state initial. final is a list of states or a function that returns the overlaps from the vector and its transforms.

        The recursion has the given number of steps, or it ends when the error at the time t_max is below tol."""
        given = not callable(final)
        dot = lambda x, y: float(np.vdot(x, y))
        v, old = initial.astype(self.dtype), None
        norm = dot(v, v)
        v = v/self.dtype(np.sqrt(norm))
        alpha, beta, overlaps, out = [], [], [], None
        for k in range(steps or max_steps):
            transform = None if given else []
            w = self.apply(v, transform)
            overlaps.append([dot(f, v) for f in final] if given else final(v, transform))
            alpha.append(dot(v, w))
            w -= self.dtype(alpha[-1])*v
            if old is not None:
                w -= self.dtype(beta[-1])*old
            beta.append(np.sqrt(dot(w, w)))
            done = beta[-1] < 1e-9*max(1.0, abs(alpha[0]))
            if done or (steps is None and k >= 8 and k % 10 == 0):
                out = Recursion(norm, np.array(alpha), np.array(beta), np.array(overlaps))
                if done or out.error(t_max) < tol:
                    return out
            old, v = v, w/self.dtype(beta[-1])
        return Recursion(norm, np.array(alpha), np.array(beta), np.array(overlaps))

    def fock(self, x, basis=None):
        """The amplitudes of a state in the NucleonBasis of all positions, with the sign of c^dag c^dag c^dag c^dag for increasing modes."""
        basis = basis or self.fock_basis()
        p, N = self.p, self.p.n_sites
        site, spin = basis.states//4, basis.states % 4
        out, factor = np.zeros(basis.dim), 1/np.sqrt(N)
        done = np.zeros(basis.dim, bool)
        for n, component in enumerate(COMPONENTS[self.S]):
            left = np.array(component)
            use = np.all(np.sort(spin, axis=1) == np.sort(left), axis=1)
            s, c = site[use], spin[use]
            order = np.argsort(np.array([component.index(k) if k in component else 9 for k in range(4)])[c], axis=1, kind="stable")
            sign = np.ones(len(s))
            for i in range(4):
                for j in range(i + 1, 4):
                    sign *= np.where(order[:, i] > order[:, j], -1, 1)
            y = np.take_along_axis(s, order, axis=1)
            weight = factor*(2.0 if component[0] == component[1] else 1.0)
            out[use] = -sign*weight*x[n][self.D[y[:, 1], y[:, 0]], self.D[y[:, 2], y[:, 0]], self.D[y[:, 3], y[:, 0]]]
            done |= use
        assert done.all()
        return out

    def fock_basis(self):
        if self.basis is None:
            o = (0, 0, 0), (0, 0, 1)
            modes = [self.p.mode(o[n if s1 == s2 else 0], s) for (s1, s2, s, n) in ((COMPONENTS[self.S][0][0], COMPONENTS[self.S][0][1], COMPONENTS[self.S][0][0], 0),
                     (COMPONENTS[self.S][0][0], COMPONENTS[self.S][0][1], COMPONENTS[self.S][0][1], 1), (COMPONENTS[self.S][0][2], COMPONENTS[self.S][0][3], COMPONENTS[self.S][0][2], 0),
                     (COMPONENTS[self.S][0][2], COMPONENTS[self.S][0][3], COMPONENTS[self.S][0][3], 1))]
            self.basis = NucleonBasis(self.p, sorted(modes), codes=quantum_number_codes(self.p))
        return self.basis

    def hamiltonian(self):
        """The sparse Hamiltonian of cubic.py in fock_basis, as a check."""
        return self.fock_basis().hamiltonian(hamiltonian_terms(self.p))

    def correlators(self, final, initial, times, dt=None):
        """C[t, f, i] for lists of states. With dt the Trotter circuit of cubic.trotter_terms with this step is used, and without it the evolution is continuous in time.

        The circuit does not conserve the total momentum and is applied in the space of all positions."""
        times = np.asarray(times, float)
        if dt is None:
            return np.stack([self.recursion(i, final, t_max=np.abs(times).max()).correlator(times) for i in initial], axis=2)
        n = np.rint(times/dt).astype(int)
        if not np.allclose(n*dt, times, atol=1e-9):
            raise ValueError("the times have to be multiples of dt")
        basis = self.fock_basis()
        step, sinks = basis.compile(trotter_terms(self.p, dt)), np.array([self.fock(f) for f in final])
        return np.stack([np.asarray(propagate(step, self.fock(i), n.max(), sinks=sinks)[0]).reshape(n.max() + 1, len(final))[n] for i in initial], axis=2)

    def resolvent(self, final, initial, z, steps=200):
        """<f| (z - H)^-1 |i> for complex energies z from the block Lanczos recursion, which contains all times."""
        out = []
        for i in initial:
            E, w = self.recursion(i, final, steps=steps).spectral()
            out.append((1/(np.atleast_1d(z)[:, None] - E)) @ w.T)
        return np.stack(out, axis=2)


class Overlaps:
    """The overlaps of a vector for S = 2 with the symmetry of the cube with all shells of dd and all states of dpn, in the order of shells and of breakup_energies.

    With the Fourier transform V(k_2, k_3, k_4) of the vector the overlap with the state sum_P f_P(k) h_(-P)(k') is 2 N^(-3/2) sum_P sum_kk' f_P(k) h_(-P)(k') V(k', P - k, -P - k')."""

    def __init__(self, p):
        self.p, L, N = p, p.L, p.n_sites
        D, half = differences(L), L//2 + 1
        minus, last = D[0], np.arange(N) % L
        self.rows = []
        rank = {s.q: n for n, s in enumerate(shells(p, "dd"))}
        for P, members in momentum_orbits(L):
            s = (P[0]*L + P[1])*L + P[2]
            k2, k3, k4 = np.broadcast_arrays(np.arange(N)[:, None], D[s][None, :], D[minus[s]][:, None])         # [k', k]
            flip = last[k4] >= half                     # the transform of a real function at -k is the complex conjugate
            k2, k3, k4 = (np.where(flip, minus[x], x) for x in (k2, k3, k4))
            index = (k2*N + k3)*(N//L*half) + k4//L*half + k4 % L
            phi = deuteron_wave(p, P)
            self.rows.append((rank[P], index.astype(np.int64), phi[minus], phi, breakup_states(p, P)[1], len(members)))

    def __call__(self, v, transform):
        V = transform[0].ravel()
        N = self.p.n_sites
        dd, rest = np.zeros(len(self.rows)), []
        for rank, index, h, phi, chi, n in self.rows:
            A = h @ V[index].real                       # the vector is even in the inversion, so that V is real
            dd[rank] = 2*N**-1.5*np.sqrt(n/2)*(phi @ A)
            rest.append(2*N**-1.5*np.sqrt(n)*(chi @ A))
        return np.concatenate([dd] + rest)
