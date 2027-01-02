"""Exact evolution of wave packets of two deuterons and of one nucleus of helium-4 on the cubic lattice (TDHF_TDCC_PLAN.md).

The Hamiltonian is that of cubic.py in a periodic box with the contact coupling g[s, s'] in MeV between the components s and s' at one site and the three-body coupling d. The component of every nucleon is conserved. The states are

d       sum_xy M[x, y] p^dag_x n^dag_y |0>, as the matrix M
dd      sum_{x1 < x2, y1 < y2} psi[(x1 x2), (y1 y2)] p^dag_x1 p^dag_x2 n^dag_y1 n^dag_y2 |0>, as a matrix with one row for each pair of sites of the protons and one column for each pair of sites of the neutrons
alpha   sum psi[x1, x2, x3, x4] c^dag_{1 x1} c^dag_{2 x2} c^dag_{3 x3} c^dag_{4 x4} |0>, as the full array

Here p and n denote the components p up and n up. The symmetric Trotter step contains the exact hopping of every nucleon and the phase of the interaction. A packet contains only bound states of the nucleus for every total momentum.

The sites are z < L//2 in the first half of the box. The first nucleus is centered in this half and has the momentum q of every nucleon along z, and the second one is displaced by L/2 and has the momentum -q.
"""
from dataclasses import dataclass
from functools import cached_property

import numba as nb
import numpy as np
import scipy.fft as fft
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh

from .dd_channels import scattering_params
from .sources import CHANNELS

E_ALPHA = -28.3             # energy of helium-4 in MeV to which the three-body coupling is fitted


@dataclass(frozen=True)
class Box:
    """A periodic box with the shape in sites, the hopping t in MeV, the couplings g[s, s'] as nested tuples in MeV, and the three-body coupling d in MeV."""
    shape: tuple
    t: float
    g: tuple
    d: float = 0.0
    a: float = 1.0

    @property
    def N(self):
        return int(np.prod(self.shape))

    @property
    def n_components(self):
        return len(self.g)

    @property
    def coupling(self):
        """The coupling of the first two components."""
        return self.g[0][1]

    @cached_property
    def x(self):
        return np.array(list(np.ndindex(*self.shape)))

    def site(self, x):
        return np.ravel_multi_index(tuple(np.moveaxis(np.asarray(x) % np.array(self.shape), -1, 0)), self.shape)

    @cached_property
    def momenta(self):
        """The momenta of the sites in units of 1/a."""
        return 2*np.pi*self.x/np.array(self.shape)

    @cached_property
    def fourier(self):
        """F[k, x] = exp(-i k x)/sqrt(N)."""
        return np.exp(-1j*self.momenta @ self.x.T)/np.sqrt(self.N)

    @cached_property
    def energies(self):
        """Kinetic energy of one nucleon for every momentum. A direction with one site has no hopping."""
        return 2*self.t*((1 - np.cos(self.momenta))*(np.array(self.shape) > 1)).sum(axis=1)

    @cached_property
    def h(self):
        return ((self.fourier.conj().T*self.energies) @ self.fourier).real

    def hopping(self, dt, dtype=complex):
        """exp(-i h dt) for one nucleon, which is a symmetric matrix."""
        return ((self.fourier.conj().T*np.exp(-1j*self.energies*dt)) @ self.fourier).astype(dtype)

    @cached_property
    def half(self):
        """One for the sites in the first half of the box along z."""
        return (self.x[:, 2] < self.shape[2]//2).astype(float)

    def layers(self, f):
        """Sum of a function of the sites over x and y."""
        return np.asarray(f).reshape(self.shape).sum(axis=(0, 1))

    def current(self, gamma):
        """Current along z from the layer z to z + 1 for the one-body density gamma[x, y] = <c^dag_y c_x>, in nucleons times MeV."""
        y = self.site(self.x + np.array([0, 0, 1]))
        link = self.h[np.arange(self.N), y]
        return self.layers(2*(link*gamma[np.arange(self.N), y].conj()).imag)*(-1)


def deuteron_box(a, L):
    p = scattering_params(a, L, 2)
    g = CHANNELS["3S1"].coupling(p)/a**3
    return Box((L,)*3, p.hopping, ((0.0, g), (g, 0.0)), 0.0, a)


def alpha_box(a, L, fit=4):
    """Four components with the mean of the couplings in 3S1 and 1S0 and with d fitted to the energy of helium-4 in the box with fit^3 sites."""
    p = scattering_params(a, L, 2)
    g = (CHANNELS["3S1"].coupling(p) + CHANNELS["1S0"].coupling(p))/2/a**3
    G = tuple(tuple(0.0 if i == j else g for j in range(4)) for i in range(4))
    small = lambda d: Box((fit,)*3, p.hopping, G, d, a)
    d = brentq(lambda d: alpha_state(small(d))[0] - E_ALPHA, 0.0, 30*abs(g), xtol=1e-4)
    return Box((L,)*3, p.hopping, G, d, a)


# Bound states

def pair_states(box):
    """Energies and wavefunctions h[P, k] of the deuteron with the momentum P, where the proton has the momentum k and the neutron P - k, and the index of P - k."""
    k, N = box.x, box.N
    other = box.site(k[:, None] - k[None])
    E, h = np.zeros(N), np.zeros((N, N))
    for P in range(N):
        pair = box.energies + box.energies[other[P]]
        low = pair.min()
        E[P] = low - brentq(lambda b: box.coupling*np.mean(1/(low - b - pair)) - 1, 1e-9, 2*abs(box.coupling), xtol=1e-13)
        h[P] = 1/(pair - E[P])
    return E, h/np.linalg.norm(h, axis=1)[:, None], other


def pair_functions(box):
    """The bound states phi[P, x, y] of a proton at x and a neutron at y for every total momentum P, as an orthonormal set."""
    _, h, other = pair_states(box)
    F, out = box.fourier.conj(), np.empty((box.N,)*3, complex)
    for P in range(box.N):
        out[P] = (F.T*h[P]) @ F[other[P]]
    return out


def envelope(box, z, q, W):
    """Factor exp(-r^2/(4 W^2) + i q r_z) of one nucleon, where r in fm is the distance from the center (0, 0, z) of the packet. The other directions are centered at the site L//2."""
    s = np.array(box.shape)
    y = ((box.x - np.array([s[0]//2, s[1]//2, z]) + s/2) % s - s/2)*box.a
    return np.exp(-(y**2).sum(axis=1)/(4*W*W) + 1j*q*y[:, 2])


def centers(box):
    """Coordinates z of the two nuclei in units of a."""
    z = (box.shape[2]//2 - 1)/2
    return z, z + box.shape[2]/2


def deuteron_packet(box, z, q, W):
    """The normalized matrix M[x, y] of a deuteron near z, and the part of the product of the state at rest and the envelopes that is bound."""
    N = box.N
    _, h, other = pair_states(box)
    F, f = box.fourier, envelope(box, z, q, W)
    rest = (F.conj().T*h[0]) @ F.conj()[other[0]]
    K = F @ (rest*np.outer(f, f)) @ F.T
    K, out = K/np.linalg.norm(K), np.zeros((N, N), complex)
    for P in range(N):
        out[np.arange(N), other[P]] = h[P]*(h[P] @ K[np.arange(N), other[P]])
    part = np.linalg.norm(out)
    return F.conj().T @ out @ F.conj()/part, part**2


def _alpha_operator(box, K=(0, 0, 0)):
    """H for the positions of three nucleons relative to the first one and the total momentum K, for an array with shape^3."""
    s, N = box.shape, box.N
    e = box.energies.reshape(s)
    k = np.ogrid[tuple(slice(n) for n in s*3)]
    kinetic = sum(e[k[3*i], k[3*i + 1], k[3*i + 2]] for i in range(3)) + e[tuple((K[j] - k[j] - k[j + 3] - k[j + 6]) % s[j] for j in range(3))]
    zero, one = (np.arange(N) == 0).astype(float), np.eye(N)
    g = box.g
    d = {(0, 1): zero[:, None, None], (0, 2): zero[None, :, None], (0, 3): zero[None, None, :], (1, 2): one[:, :, None], (1, 3): one[:, None, :], (2, 3): one[None, :, :]}
    V = sum(g[i][j]*v for (i, j), v in d.items()) + box.d*sum(d[i, j]*d[j, m] for i, j, m in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)))
    V = np.broadcast_to(V, (N,)*3).reshape(s*3)

    def apply(f):
        f = f.reshape(s*3)
        return fft.ifftn(kinetic*fft.fftn(f, workers=-1), workers=-1) + V*f
    return apply


def alpha_state(box, K=(0, 0, 0), start=None):
    """Energy and normalized function f[x2 - x1, x3 - x1, x4 - x1] of helium-4 with the total momentum K, where the state is exp(i K x1) f."""
    apply, n = _alpha_operator(box, K), box.N**3
    if start is None:
        one = np.exp(-2.0*(np.minimum(box.x, np.array(box.shape) - box.x)**2).sum(axis=1)**0.5)
        start = np.einsum("i,j,k->ijk", one, one, one).ravel()
    e, v = eigsh(LinearOperator((n, n), matvec=lambda f: apply(f).ravel(), dtype=complex), k=1, which="SA", v0=start.astype(complex).ravel(), tol=1e-7)
    f = v[:, 0]*np.exp(-1j*np.angle(v[:, 0].sum()))
    return float(e[0]), f.reshape((box.N,)*3)


def alpha_packet(box, z, q, W, dtype=complex):
    """The normalized array psi[x1, x2, x3, x4] of helium-4 near z with the envelope of every nucleon, and the bound part."""
    N, D = box.N, box.site(box.x[:, None] - box.x[None])          # D[x, y] is the site of x - y
    f, rest = envelope(box, z, q, W), alpha_state(box)[1]
    rows = lambda u, x: u[np.ix_(D[:, x], D[:, x], D[:, x])]       # the function of x2 - x1, x3 - x1, x4 - x1 for x1 = x
    naive = np.empty((N,)*4, dtype)
    for x in range(N):
        naive[x] = f[x]*rows(rest, x)*np.einsum("i,j,k->ijk", f, f, f)
    norm = np.sqrt(sum(np.vdot(v, v).real for v in naive))
    add = box.site(box.x[:, None] + box.x[None])                    # the site of x + r
    relative = np.empty((N,)*4, dtype)                              # [x1, r2, r3, r4]
    for x in range(N):
        relative[x] = naive[x][np.ix_(add[x], add[x], add[x])]/norm
    del naive
    relative = (box.fourier @ relative.reshape(N, -1)).reshape((N,)*4).astype(dtype)        # the first index is the total momentum
    part = 0.0
    for K in range(N):
        e, u = alpha_state(box, tuple(box.x[K]), rest)
        c = np.vdot(u, relative[K])
        relative[K], part = c*u, part + abs(c)**2
    relative = (box.fourier.conj().T @ relative.reshape(N, -1)).reshape((N,)*4).astype(dtype)/np.sqrt(part)
    for x in range(N):
        relative[x] = rows(relative[x], x)
    return relative, part


# Two deuterons

@nb.njit(parallel=True, cache=True)
def _gather(psi, s, e, i, j, columns, X):
    for r in nb.prange(e - s):
        for p in range(len(i)):
            v = psi[p, s + r] if columns else psi[s + r, p]
            X[r, i[p], j[p]] = v
            X[r, j[p], i[p]] = -v


@nb.njit(fastmath=True, cache=True)
def _axis(re, im, ore, oim, ur, ui, pre, L, post, N):
    """One direction of the hopping for the first nucleon of a block. Every row contains the positions of the second nucleon."""
    for b in range(pre):
        for l in range(L):
            r, i = ore[(b*L + l)*post*N:(b*L + l + 1)*post*N], oim[(b*L + l)*post*N:(b*L + l + 1)*post*N]
            r[:] = 0
            i[:] = 0
            for m in range(L):
                u, v = ur[l, m], ui[l, m]
                x, y = re[(b*L + m)*post*N:(b*L + m + 1)*post*N], im[(b*L + m)*post*N:(b*L + m + 1)*post*N]
                for k in range(post*N):
                    r[k] += u*x[k] - v*y[k]
                    i[k] += u*y[k] + v*x[k]


@nb.njit(cache=True)
def _transpose(x, y, N, factor):
    """y = factor x^T in blocks that remain in the cache."""
    for s in range(0, N, 16):
        for t in range(0, N, 16):
            for k in range(s, min(s + 16, N)):
                for l in range(t, min(t + 16, N)):
                    y[l*N + k] = factor*x[k*N + l]


@nb.njit(fastmath=True, cache=True)
def _hop_rows(buffer, count, ur, ui, shape, kind):
    """U X U^T for the antisymmetric matrices X of the positions of two equal nucleons in the first rows of buffer. ur and ui are the real and imaginary parts of the hopping in the three directions."""
    N = shape[0]*shape[1]*shape[2]
    re, im, ore, oim = np.zeros(N*N, kind), np.zeros(N*N, kind), np.zeros(N*N, kind), np.zeros(N*N, kind)
    for r in range(count):
        p, row = 0, buffer[r]
        re[:] = 0
        im[:] = 0
        for x in range(N):
            for y in range(N - 1 - x):
                re[x*(N + 1) + 1 + y], im[x*(N + 1) + 1 + y] = row[p + y].real, row[p + y].imag
            p += N - 1 - x
        _transpose(re, ore, N, -1)
        _transpose(im, oim, N, -1)
        for x in range(N*N):
            re[x] += ore[x]
            im[x] += oim[x]
        for turn in range(2):
            pre = 1
            for d in range(3):
                L = shape[d]
                _axis(re, im, ore, oim, ur[d], ui[d], pre, L, N//(pre*L), N)
                re, im, ore, oim = ore, oim, re, im
                pre *= L
            if turn == 0:
                _transpose(re, ore, N, 1)
                _transpose(im, oim, N, 1)
                re, im, ore, oim = ore, oim, re, im
        p = 0
        for x in range(N):                      # the result is the transpose, which has the opposite sign
            for y in range(N - 1 - x):
                row[p + y] = -complex(re[x*(N + 1) + 1 + y], im[x*(N + 1) + 1 + y])
            p += N - 1 - x


@nb.njit(parallel=True, cache=True)
def _hop(psi, columns, ur, ui, shape, width, kind):
    """The hopping of the two nucleons of one component. Blocks of rows or columns are copied, so that the access to the columns is not slower than that to the rows."""
    n = len(psi)
    for c in nb.prange((n + width - 1)//width):
        first, count = c*width, min(width, n - c*width)
        buffer = np.zeros((width, n), psi.dtype)
        if columns:
            for p in range(n):
                for r in range(count):
                    buffer[r, p] = psi[p, first + r]
        else:
            buffer[:count] = psi[first:first + count]
        _hop_rows(buffer, count, ur, ui, shape, kind)
        if columns:
            for p in range(n):
                for r in range(count):
                    psi[p, first + r] = buffer[r, p]
        else:
            psi[first:first + count] = buffer[:count]


@nb.njit(parallel=True, cache=True)
def _phase(psi, i, j, f):
    for p in nb.prange(len(i)):
        for q in range(len(i)):
            n = (i[p] == i[q]) + (i[p] == j[q]) + (j[p] == i[q]) + (j[p] == j[q])
            if n:
                psi[p, q] *= f[n]


@nb.njit(parallel=True, cache=True)
def _counts(bra, psi, i, j, half):
    """Sum of bra^* psi for each number of nucleons in the first half, and the same with the number of pairs at one site as a factor."""
    n, out, pairs = len(i), np.zeros((len(i), 5), np.complex128), np.zeros(len(i), np.complex128)
    for p in nb.prange(n):
        for q in range(n):
            r = np.complex128(np.conj(bra[p, q])*psi[p, q])
            out[p, half[i[p]] + half[j[p]] + half[i[q]] + half[j[q]]] += r
            pairs[p] += r*((i[p] == i[q]) + (i[p] == j[q]) + (j[p] == i[q]) + (j[p] == j[q]))
    return out.sum(axis=0), pairs.sum()


@nb.njit(parallel=True, cache=True)
def _add_products(psi, i, j, A, B, c):
    """psi += c times the sum over the exchanges of the protons and of the neutrons of A[x1, y1] B[x2, y2]."""
    for p in nb.prange(len(i)):
        x, y = i[p], j[p]
        for q in range(len(i)):
            k, l = i[q], j[q]
            psi[p, q] += c*(A[x, k]*B[y, l] + A[y, l]*B[x, k] - A[x, l]*B[y, k] - A[y, k]*B[x, l])


@nb.njit(parallel=True, cache=True)
def _contract(psi, i, j, g, N, blocks):
    out = np.zeros((blocks, N, N), np.complex128)
    for b in nb.prange(blocks):
        for p in range(b, len(i), blocks):
            x, y = i[p], j[p]
            for q in range(len(i)):
                k, l, v = i[q], j[q], psi[p, q]
                out[b, x, k] += v*g[y, l]
                out[b, x, l] -= v*g[y, k]
                out[b, y, k] -= v*g[x, l]
                out[b, y, l] += v*g[x, k]
    return out.sum(axis=0)


@nb.njit(parallel=True, cache=True)
def _first(psi, x1, index, sign, i, j, out):
    """out[y1, x2, y2] = Psi(x1, x2, y1, y2) for one x1."""
    for x2 in nb.prange(len(index)):
        p, s = index[x1, x2], sign[x1, x2]
        for q in range(len(i)):
            v = psi[p, q]*s if s else 0*psi[p, q]
            out[i[q], x2, j[q]] = v
            out[j[q], x2, i[q]] = -v


class TwoDeuterons:
    """States of two protons and two neutrons as the matrix psi[pair, pair] with the norm one."""

    def __init__(self, box, block=256):
        self.box, self.block, N = box, block, box.N
        self.i, self.j = (x.astype(np.int64) for x in np.triu_indices(N, 1))
        self.n = len(self.i)
        self.index, self.sign = np.zeros((N, N), np.int64), np.zeros((N, N), np.int64)
        self.index[self.i, self.j] = self.index[self.j, self.i] = np.arange(self.n)
        self.sign[self.i, self.j], self.sign[self.j, self.i] = 1, -1
        self.n_half = box.half.astype(np.int64)

    def zeros(self, dtype=complex):
        return np.zeros((self.n, self.n), dtype)

    def pairs(self, M):
        """The elements x1 < x2 of a matrix."""
        return M[self.i, self.j]

    def matrix(self, v):
        """The antisymmetric matrix of the elements x1 < x2."""
        M = np.zeros((self.box.N,)*2, v.dtype)
        M[self.i, self.j], M[self.j, self.i] = v, -v
        return M

    def product(self, A, B, dtype=complex):
        """The normalized state of two deuterons with the matrices A and B, and its norm before the normalization, which is 1 without an overlap."""
        psi = self.zeros(dtype)
        _add_products(psi, self.i, self.j, A.astype(dtype), B.astype(dtype), 1.0)
        norm = self.norm(psi)
        psi /= np.sqrt(norm)
        return psi, norm

    def norm(self, psi):
        return float(sum(np.vdot(r, r).real for r in psi))

    def _blocks(self):
        for s in range(0, self.n, self.block):
            yield s, min(s + self.block, self.n)

    def hop(self, psi, dt):
        """Apply exp(-i h dt) to all nucleons in place. The three directions are applied separately, since their hopping commutes."""
        kind = psi.real.dtype
        U = []
        for s in self.box.shape:
            k = 2*np.pi*np.arange(s)/s
            e = 2*self.box.t*(1 - np.cos(k))*(s > 1)
            U.append(np.exp(1j*np.outer(k, np.arange(s)) - 1j*e[:, None]*dt).T @ np.exp(-1j*np.outer(k, np.arange(s)))/s)
        ur, ui = (tuple(np.ascontiguousarray(f(u)).astype(kind) for u in U) for f in (np.real, np.imag))
        for columns in (True, False):
            _hop(psi, columns, ur, ui, self.box.shape, 32, kind)

    def evolve(self, psi, dt, n):
        """n symmetric steps in place."""
        f = np.exp(-1j*self.box.coupling*dt*np.arange(3)).astype(psi.dtype)
        self.hop(psi, dt/2)
        for k in range(n):
            _phase(psi, self.i, self.j, f)
            self.hop(psi, dt if k < n - 1 else dt/2)
        return psi

    def density(self, psi, bra=None):
        """gamma[s, x, y] = <c^dag_{s y} c_{s x}>, with a different state at the left if bra is given."""
        N, out = self.box.N, np.zeros((2, self.box.N, self.box.N), complex)
        X, Y = (np.zeros((self.block, N, N), psi.dtype) for _ in range(2))
        for c, columns in enumerate((True, False)):
            for s, e in self._blocks():
                x = y = X[:e - s]
                _gather(psi, s, e, self.i, self.j, columns, x)
                if bra is not None:
                    y = Y[:e - s]
                    _gather(bra, s, e, self.i, self.j, columns, y)
                out[c] += x.reshape(-1, N).T @ y.reshape(-1, N).conj()
        return out

    def contract(self, psi, g):
        """sum_{x2 y2} Psi(x, x2, y, y2) g[x2, y2] for the antisymmetric function Psi of all sites."""
        return _contract(psi, self.i, self.j, np.asarray(g, complex), self.box.N, nb.get_num_threads())

    def bound(self, psi, phi, bra=None):
        """The number of bound deuterons sum_P <D^dag_P D_P>, and sum_PP' <D^dag_P D^dag_P' D_P' D_P>/2, which is the probability that the state contains two bound deuterons if they are separated.

        D^dag_P creates the bound state phi[P] of pair_functions. The operators of two deuterons are not orthogonal if they overlap, so that the second number is not a probability at these times."""
        N = self.box.N

        def amplitudes(state):
            B, part = np.zeros((N, N*N), state.dtype), np.zeros((N, N, N), state.dtype)
            f = phi.conj().astype(state.dtype)
            for x in range(N):
                _first(state, x, self.index, self.sign, self.i, self.j, part)
                B += np.ascontiguousarray(f[:, x]) @ part.reshape(N, -1)
            return B, B @ f.reshape(N, -1).T
        B, A = amplitudes(psi)
        C, D = (B, A) if bra is None else amplitudes(bra)
        return np.vdot(C, B), np.vdot(D, A)/2

    def observables(self, psi, bra=None, phi=None):
        """Dictionary of the observables <bra| O |psi>/<bra|psi>, with bra = psi if it is not given."""
        gamma = self.density(psi, bra)
        half, pairs = _counts(psi if bra is None else bra, psi, self.i, self.j, self.n_half)
        norm = half.sum()
        out = summary(self.box, gamma/norm, half/norm, pairs/norm, self.box.coupling*pairs/norm)
        out["norm"] = norm
        if phi is not None:
            n, two = self.bound(psi, phi, bra)
            out.update(n_bound=n/norm, two_bound=two/norm)
        return out if bra is not None else {k: np.real(v) for k, v in out.items()}


def summary(box, gamma, half, pairs, interaction):
    """The observables of every method. half contains the probabilities of the number of nucleons in the first half."""
    n, k = np.arange(len(half)), np.einsum("kx,sxy,ky->k", box.fourier, gamma, box.fourier.conj(), optimize=True)
    mean = half @ n
    return dict(density=box.layers(np.einsum("sxx->x", gamma)), current=box.current(gamma.sum(axis=0)), momentum=box.layers(k), energy=np.sum(box.h*gamma.sum(axis=0).T) + interaction,
                mean=mean, variance=half @ n**2 - mean**2, half=half, pairs=pairs)


# One nucleus

def evolve_deuteron(box, M, dt, n):
    full, half, f = box.hopping(dt), box.hopping(dt/2), np.exp(-1j*box.coupling*dt)
    M = half @ M @ half
    for k in range(n):
        M = M.copy()
        M[np.diag_indices(box.N)] *= f
        U = full if k < n - 1 else half
        M = U @ M @ U
    return M


def deuteron_observables(box, M):
    gamma = np.array([M @ M.conj().T, M.T @ M.conj()])
    r, t = np.abs(M)**2, box.half
    both, one = t @ r @ t, t @ r.sum(axis=1) + t @ r.sum(axis=0)
    pairs = np.trace(r)
    return {k: np.real(v) for k, v in summary(box, gamma, np.array([1 - one + both, one - 2*both, both]), pairs, box.coupling*pairs).items()}


def deuteron_bound(M, phi):
    """Probability of the bound states of pair_functions."""
    return float(np.sum(np.abs(phi.reshape(len(phi), -1).conj() @ M.ravel())**2))


def alpha_phase(box, dt, dtype=complex):
    """exp(-i V dt) for four different nucleons."""
    d, g = np.eye(box.N), box.g
    a, b, c, e = d[:, :, None, None], d[:, None, :, None], d[:, None, None, :], d[None, :, :, None]
    f, h = d[None, :, None, :], d[None, None, :, :]
    V = (g[0][1]*a + g[0][2]*b + g[0][3]*c + g[1][2]*e + g[1][3]*f + g[2][3]*h).astype(np.float32 if dtype == np.complex64 else float)
    for x, y in ((a, b), (a, c), (b, c), (e, f)):
        V += (box.d*x*y).astype(V.dtype)
    return np.exp(-1j*dt*V).astype(dtype), V


def evolve_alpha(box, psi, dt, n, phase=None):
    phase = alpha_phase(box, dt, psi.dtype)[0] if phase is None else phase
    full, half = box.hopping(dt, psi.dtype), box.hopping(dt/2, psi.dtype)

    def hop(psi, U):
        for _ in range(4):
            psi = (psi.reshape(box.N, -1).T @ U).reshape((box.N,)*4)
        return psi
    psi = hop(psi, half)
    for k in range(n):
        psi *= phase
        psi = hop(psi, full if k < n - 1 else half)
    return psi


def alpha_observables(box, psi, V, bra=None):
    """The observables of four different nucleons. V is the second result of alpha_phase, and pairs is the number of pairs at one site."""
    N, gamma = box.N, np.zeros((4, box.N, box.N), complex)
    left = psi if bra is None else bra
    norm = np.vdot(left, psi)
    x, y = psi, left
    for s in range(4):
        x, y = x.reshape(N, -1), y.reshape(N, -1)
        gamma[s] = x @ y.conj().T
        x, y = x.T, y.T
    r = (left.conj()*psi).reshape((N,)*4)
    interaction = np.sum(r*V)
    both = [np.einsum(k, r) for k in ("aacd->", "abad->", "abca->", "abbd->", "abcb->", "abcc->")]
    for s in range(4):                                  # the distribution of each nucleon over the two halves
        r = np.stack([box.half @ r.reshape(N, -1), (1 - box.half) @ r.reshape(N, -1)], axis=-1)
    r = r.reshape((2,)*4)
    half = np.zeros(5, complex)
    for k in np.ndindex(*r.shape):
        half[4 - sum(k)] += r[k]
    out = summary(box, gamma/norm, half/norm, sum(both)/norm, interaction/norm)
    out["norm"] = norm
    return out if bra is not None else {k: np.real(v) for k, v in out.items()}


def overlap(box, first, second):
    """Overlap of two densities along z, sum_z min(n_1, n_2)/2 for nuclei with two nucleons, normalized to one for equal densities."""
    return float(np.minimum(first, second).sum()/min(first.sum(), second.sum()))
