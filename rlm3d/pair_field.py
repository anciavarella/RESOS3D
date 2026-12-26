"""Two deuterons with S = 2 from two separately evolved products c c, each with a cutoff of the rank and a mean field from the other pair.

The operator is O = sum_a A_a B_a, where A_a and B_a are sums of products c(proton) c(neutron) for a = (K, M, m), the angular momentum of a pair and its position, with the wavefunctions of the deuterons of exact4b.py. The evolved product is

    B(t) = sum x_2 c c + sum x_3 c^dag c c c + sum x_4 c^dag c^dag c c c c,

and the terms above the rank R are deleted, or replaced by their contractions with the density of the other pair (separate_field.py). The operator A acts on <0| and is exact with the rank 2. The fields are

none      deletion of the terms above R in B
second    field of the density of <0| A_a(t) in B, and A is exact
both      field of <0| A_a(t) in B, and field of <0| B_a(t) in A. The field in A also acts on the vacuum, so that A is not exact.

All modes are those of protons and neutrons with spin up. The state of four nucleons is used for the correlator, so that this module only tests the truncation.
"""
import numpy as np
import scipy.sparse as sp

from .angular import cg, orbitals
from .dd_propagation import interaction_terms
from .hamiltonian import one_body_terms
from .separate_field import SparseSectors, derivative

FIELDS = ("none", "second", "both")


class PairFields:
    def __init__(self, T, multipoles):
        """T is a TwoDeuterons, and multipoles contains the functions F_K of its sources."""
        p, d = T.p, T.p.modes_per_radius
        self.p = p
        self.modes = [j for j in range(p.n_modes) if j % 4 < 2]
        index = {j: i for i, j in enumerate(self.modes)}
        terms = [t for t in one_body_terms(p) if t.cre[0] in index] + interaction_terms(p, T.c, ((0, 1),))
        self.S = S = SparseSectors([t._replace(cre=tuple(index[j] for j in t.cre), ann=tuple(index[j] for j in t.ann)) for t in terms], len(self.modes), 4)
        o, pairs = orbitals(p.l_max), T.deuterons()

        def bra(K, M):
            """<0| c(proton) c(neutron) for a pair with K and M at each radius, as an array (radius, pair)."""
            out = np.zeros((p.n_r, S.dim[2]))
            for i, (a, x) in enumerate(o):
                for j, (b, y) in enumerate(o):
                    if x + y != M or not abs(a - b) <= K <= a + b:
                        continue
                    w = cg(a, x, b, y, K, M)
                    for n in range(p.n_r):
                        for n2 in range(p.n_r):
                            u, v = index[n*d + 4*i], index[n2*d + 4*j + 1]
                            out[:, S.index[2][min(u, v), max(u, v)]] += (-1 if u < v else 1)*w*pairs[K, a, b, n, n2]
            return out
        # by the reflection M -> -M only M >= 0 is required. first[source, a] and second[a] are the bras of A and B
        first, second, weight = [], [], []
        for K in range(2*p.l_max + 1):
            for M in range(K + 1):
                x, y = bra(K, M), bra(K, -M)
                if not x.any():
                    continue
                for m in range(p.n_r):
                    first.append([(-1)**M*F[K][:, m] @ x for F in multipoles])
                    second.append(y[m])
                    weight.append(1 if M == 0 else 2)
        self.first, self.second, self.weight = np.array(first).transpose(1, 0, 2), np.array(second), weight
        self.levels = np.linalg.eigh(S.h[2].toarray())
        self.sinks = self.state(self.first, None, True)

    def evolved(self, x, t):
        """The exact evolution of the bras x of a pair."""
        e, u = self.levels
        return ((x @ u)*np.exp(-1j*e*t)) @ u.T

    def state(self, first, second, full=False):
        """<0| O for the bras first[source, a] and the tensors second[a] of B, summed over a. With full = True the operators at t = 0 are used, for M and -M."""
        S, out = self.S, []
        tensors = [{2: self.S_matrix(x)} for x in self.second] if full else second
        for x in first:
            out.append(sum(w*S.multiply(2, y.astype(complex), 2, z) for w, y, z in zip(self.weight, x, tensors)))
        return np.array(out)

    def S_matrix(self, x):
        return sp.csr_matrix(x[None, :].astype(complex))

    def density(self, psi):
        return self.S.density(psi, 2)

    def tensors(self, a, rank):
        S = self.S
        return {r: self.S_matrix(self.second[a]) if r == 2 else sp.csr_matrix((S.dim[r - 2], S.dim[r]), dtype=complex) for r in range(2, rank + 1)}

    def evolve(self, a, rank, field, dt, n_steps, every, source=0):
        """The tensors of B_a and the bras of A_a at the times k every dt. The field is that of the source with the index source, and the time-dependent density is taken at the center of a step."""
        S, out = self.S, []
        x = self.tensors(a, rank)
        first = self.first[:, a].astype(complex)
        top = min(rank + 1, 4) if field != "none" else rank

        def step(x, rho, top, rank):
            f = lambda y: derivative(S, 2, y, rank, top, rho)
            add = lambda h, z: {r: (x[r] + h*z[r]) for r in x}
            k1 = f(x)
            k2 = f(add(dt/2, k1))
            k3 = f(add(dt/2, k2))
            k4 = f(add(dt, k3))
            return {r: (x[r] + dt/6*(k1[r] + 2*k2[r] + 2*k3[r] + k4[r])).tocsr() for r in x}
        if field == "both":             # A for every source, in which only the terms of rank 2 act on the vacuum
            y = [{r: self.S_matrix(v) if r == 2 else 0*self.tensors(a, rank)[r] for r in range(2, rank + 1)} for v in self.first[:, a]]
        for i in range(n_steps + 1):
            if i % every == 0:
                bras = [np.asarray(z[2].todense()).ravel() for z in y] if field == "both" else self.evolved(first, i*dt)
                out.append((np.array(bras), x))
            if i == n_steps:
                break
            t = (i + 0.5)*dt
            rho = None if field == "none" else self.density(self.evolved(first[source], t))
            new = step(x, rho, top, rank)
            if field == "both":
                other = self.density(self.evolved(self.second[a], t))
                y = [step(z, other, top, rank) for z in y]
            x = new
        return out

    def correlator(self, rank, field, dt, n_steps, every, map=map, source=0):
        """<0| O(t) O^dag |0> with the index (time, sink, source), relative to the element (source, source) at t = 0."""
        use = [a for a in range(len(self.second)) if np.abs(self.first[source, a]).max() > 1e-12]
        runs = list(map(_run, [(self, a, rank, field, dt, n_steps, every, source) for a in use]))
        total = sum(runs)
        return total/total[0, source, source]


def _run(job):
    self, a, rank, field, dt, n_steps, every, source = job
    out = []
    for bras, x in self.evolve(a, rank, field, dt, n_steps, every, source):
        psi = np.array([self.S.multiply(2, y, 2, x) for y in bras])*self.weight[a]
        out.append(psi @ self.sinks.T)
    return np.array(out)
