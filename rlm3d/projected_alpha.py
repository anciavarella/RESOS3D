"""Vectors of the truncated evolution with the metric of the nucleus (probe_projection.py) for the model of helium-4 in the periodic box (Alpha in alpha_cubic.py).

The operators have the momentum q of the probe. With E_kk' = sum_s c^dag_ks c_k's they are

    P1   O_d = sum_x exp(-i q x) E_x,x+d
    P2n  P1 and O_de = sum_x exp(-i q x) E_x,x+d n_(x+d+e) with e equal to 0 or a neighbor of 0
    P2   P1 and O_de for all e,

which are N, 8 N, and N + N^2 operators for N sites. The operator O with d = 0 of P1 is Theta_q. The site x + d is the new site of the nucleon that is moved in |b> = O^dag |Psi>, and n contains this nucleon, as in probe_projection.py.

A state with the total momentum q is exp(i q x_1) f(x_2 - x_1, x_3 - x_1, x_4 - x_1). The vectors are symmetric in the four nucleons, so that f is symmetric in its three arguments, and only the elements with sorted sites are stored. All
vectors with q different from zero are orthogonal to |Psi>. S and K are complex and Hermitian.
"""
from itertools import permutations

import numpy as np

from .probe_projection import SETS


def symmetric_states(L, q):
    """The number of states of four nucleons with the momentum q that are symmetric in their positions, from the number of the sets of four sites that are invariant under each translation."""
    N, total = L**3, 0
    for r in np.ndindex(L, L, L):
        order = int(np.lcm.reduce([L//np.gcd(L, x) for x in r]))
        orbits, k = N//order, 4//order if 4 % order == 0 else 0
        fixed = 0 if k == 0 else np.prod([orbits + i for i in range(k)])//np.prod(np.arange(1, k + 1))
        total += fixed*np.exp(-2j*np.pi*np.dot(q, r)/L)
    return round(total.real/N)


class MomentumVectors:
    def __init__(self, alpha, f, q, name="P1"):
        """f is the real function of the state with total momentum zero, symmetric in the nucleons and normalized."""
        if name not in SETS[:3]:
            raise ValueError(f"the set has to be one of {SETS[:3]}")
        self.X, self.q, L = alpha, q, alpha.p.L
        N = self.N = L**3
        self.f, self.dim = f.reshape((N,)*3), symmetric_states(L, q)
        c = self.c = np.array(list(np.ndindex(L, L, L)))
        site = lambda x: (x % L) @ np.array([L*L, L, 1])
        self.plus, self.minus = site(c[:, None] + c[None]), site(c[:, None] - c[None])         # sites of x + y and x - y
        self.phase = np.exp(2j*np.pi*(c @ np.array(q))/L)
        i, j, k = np.meshgrid(*(np.arange(N),)*3, indexing="ij", sparse=True)
        rows = np.flatnonzero(((i <= j) & (j <= k)).ravel())
        self.sites = np.array(np.unravel_index(rows, (N,)*3))
        a, b, d = self.sites
        equal = (a == b).astype(int) + (b == d)
        self.root = np.sqrt(np.array([6, 3, 1])[equal])
        self.place = np.zeros((N,)*3, int)
        for p in permutations(range(3)):
            self.place[tuple(self.sites[list(p)])] = np.arange(len(rows))
        near = [e for e in range(N) if np.minimum(c[e], L - c[e]).sum() <= 1]
        self.ops = [(d,) for d in range(N)]
        if name != "P1":
            self.ops += [(d, e) for d in range(N) for e in (near if name == "P2n" else range(N))]
        self.near = set(near)
        self.kinetic = alpha.kinetic(q)
        T0 = alpha.kinetic((0, 0, 0))
        Hf = alpha.apply(self.f, T0).reshape((N,)*3)
        self.energy = float(np.sum(self.f*Hf))
        self.defect = Hf - self.energy*self.f                   # (H - E) |Psi>
        self.B = self.vectors(self.f)

    def subset(self, name):
        """The positions of the operators of a set."""
        return np.array([i for i, o in enumerate(self.ops) if len(o) == 1 or (name == "P2n" and o[1] in self.near) or name == "P2"])

    def vectors(self, f):
        """The elements of O^dag f for all operators with the square root of the multiplicity, as an array (R, j)."""
        x = [np.zeros_like(self.sites[0]), *self.sites]         # the sites of the four nucleons
        out = np.zeros((len(self.root), len(self.ops)), complex)
        wide = len(self.ops) > self.N
        # number[R, y] is the number of nucleons at the site y
        number = np.zeros((len(self.root), self.N))
        for y in x:
            np.add.at(number, (np.arange(len(y)), y), 1)
        density = [number[np.arange(len(y))[:, None], self.plus[y]] for y in x]                 # number of nucleons at x_j + e
        column = {o: i for i, o in enumerate(self.ops)}
        for d in range(self.N):
            for j in range(4):
                old = self.minus[x[j], d]                       # the site x_j - d of the nucleon before the hop
                y = [old if m == j else x[m] for m in range(4)]
                term = self.phase[old]*f[tuple(self.minus[y[m], y[0]] for m in (1, 2, 3))]*self.root
                out[:, d] += term
                if wide:
                    spectators = [o[1] for o in self.ops[self.N:] if o[0] == d]
                    first = column[d, spectators[0]]
                    out[:, first:first + len(spectators)] += term[:, None]*density[j][:, spectators]
        return out

    def image(self, v):
        """(H - E) v for the columns of v."""
        out = np.zeros_like(v)
        for j in range(v.shape[1]):
            full = (v[:, j]/self.root)[self.place]
            out[:, j] = self.X.apply(full, self.kinetic).reshape(-1)[np.ravel_multi_index(self.sites, (self.N,)*3)]*self.root - self.energy*v[:, j]
        return out

    def matrices(self, commutator=True, chunk=256):
        """S and the two forms of K for all operators. The images (H - E)|b_j> are formed in blocks and are not stored."""
        B, M = self.B, len(self.ops)
        S, K = np.zeros((M, M), complex), np.zeros((M, M), complex)
        overlap = lambda v: (v.conj().T @ B).conj().T                       # <b_i|v> without a copy of B
        for lo in range(0, M, chunk):
            use = slice(lo, min(lo + chunk, M))
            S[:, use], K[:, use] = overlap(B[:, use]), overlap(self.image(B[:, use]))
        out = dict(S=(S + S.conj().T)/2, hamiltonian=(K + K.conj().T)/2, asymmetry=np.abs(K - K.conj().T).max()/np.abs(K).max())
        if commutator:
            D = self.vectors(self.defect)
            for lo in range(0, M, chunk):
                use = slice(lo, min(lo + chunk, M))
                K[:, use] -= overlap(D[:, use])
            out["commutator"] = K
        return out

    def residual(self, probe, thetas, use):
        """r of OperatorVectors.residual for the rows of thetas and the operators use."""
        B = self.B if len(use) == len(self.ops) else self.B[:, use]           # no copy for the largest set
        u = self.image(B @ thetas.conj().T)
        c = probe.x.T @ (u.conj().T @ B).conj().T
        return np.sqrt(np.maximum((np.abs(u)**2).sum(axis=0) - (np.abs(c)**2).sum(axis=0), 0))
