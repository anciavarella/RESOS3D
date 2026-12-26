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


class PairRankThree:
    """The equation of motion of a pair operator B(t) with the rank 3 and a mean field, for operators that change the sign if protons and neutrons are exchanged (isospin zero).

    With the operators s_i of one species and o_m of the other one, and the N orbitals of each species,

        B = sum x[i, m] o_m s_i + (1/2) sum y[k, i, j, m] (s^dag_k o_m s_j s_i - (s <-> o)),

    where y is antisymmetric in i and j, so that only one block of the tensor of rank 3 is stored. rho is the density of each species. The terms of rank 4 enter only with one contraction with rho, as in RankTwo of nd_separate.py. The magnetic
    quantum number and the parity are conserved, and every term is a product of matrices for each value of these numbers of a pair of indices.
    """

    def __init__(self, S, modes, p):
        self.S, self.N, self.modes = S, len(modes)//2, modes
        N, o, d = self.N, orbitals(p.l_max), p.modes_per_radius
        self.species = np.array([j % 4 for j in modes])
        self.orbital = np.empty(len(modes), int)
        labels = []
        for i, j in enumerate(modes):
            if j % 4 == 0:
                self.orbital[i] = len(labels)
                labels.append(o[j % d//4])
        first = {j: self.orbital[i] for i, j in enumerate(modes) if j % 4 == 0}
        for i, j in enumerate(modes):
            if j % 4 == 1:
                self.orbital[i] = first[j - 1]
        l, m = np.array(labels).T
        self.charge = m + (4*p.l_max + 3)*(l % 2)*10            # m, and the parity in a separate range
        self.m, self.parity = m, l % 2
        protons = np.flatnonzero(self.species == 0)
        self.t = S.h[1].toarray()[np.ix_(protons, protons)]
        w = S.interaction.tocoo()
        pairs = np.array(S.sets[2])
        K, M = pairs[w.row], pairs[w.col]
        self.vs, self.vo = np.zeros((N,)*4), np.zeros((N,)*4)
        orb, sp_ = self.orbital, self.species
        same = (sp_[K] == 0).all(axis=1) & (sp_[M] == 0).all(axis=1)
        a, b, c, e, v = orb[K[same, 0]], orb[K[same, 1]], orb[M[same, 0]], orb[M[same, 1]], w.data[same]
        for s1, x, y in ((1, a, b), (-1, b, a)):
            for s2, z, q in ((1, c, e), (-1, e, c)):
                self.vs[x, y, z, q] = s1*s2*v
        mixed = (sp_[K].sum(axis=1) == 1) & (sp_[M].sum(axis=1) == 1)
        K, M, v = K[mixed], M[mixed], w.data[mixed]
        s1, s2 = (np.where(sp_[x[:, 0]] == 0, 1, -1) for x in (K, M))
        order = lambda x: (np.where(sp_[x[:, 0]] == 0, orb[x[:, 0]], orb[x[:, 1]]), np.where(sp_[x[:, 0]] == 0, orb[x[:, 1]], orb[x[:, 0]]))
        (a, b), (c, e) = order(K), order(M)
        self.vo[a, b, c, e] = s1*s2*v
        self.lead_s = sp.csr_matrix(self.vs.transpose(1, 2, 3, 0).reshape(N**3, N))
        self.lead_o = sp.csr_matrix(self.vo.transpose(0, 2, 3, 1).reshape(N**3, N))
        self._blocks = {}

    # quantum numbers -------------------------------------------------------------------------------------------------

    def blocks(self, total, kind):
        """For each value of the quantum numbers of a pair of indices, the pairs (first two and last two indices) of an arrangement of y.

        kind = "in" is the arrangement of two annihilation operators in the last place, y[(k, a), (b, c)], and kind = "out" is y[(k, a), (b, c)] with the conserved numbers of the pair (k, a). The pairs are the same, and total = (m, parity) is that of B.
        """
        key = total, kind
        if key not in self._blocks:
            m, q = self.m, self.parity
            both = (m[:, None] + m).ravel(), ((q[:, None] + q) % 2).ravel()
            left = (m - m[:, None]).ravel(), ((q[:, None] + q) % 2).ravel()             # (k, a) with -m_k + m_a
            out = []
            for value in np.unique(both[0]):
                for parity in (0, 1):
                    cols = np.flatnonzero((both[0] == value) & (both[1] == parity))
                    rows = np.flatnonzero((left[0] == total[0] - value) & (left[1] == (total[1] + parity) % 2))
                    if len(cols) and len(rows):
                        out.append((rows, cols))
            self._blocks[key] = out
        return self._blocks[key]

    # equation of motion ----------------------------------------------------------------------------------------------

    def field(self, rho, total):
        """The matrices of the equation of motion for rho (or None) and the quantum numbers total of B."""
        N, one, vs, vo = self.N, np.eye(self.N), self.vs, self.vo
        square = lambda x: x.reshape(N*N, N*N)
        f = self.t.astype(complex)
        if rho is not None:
            f = f + np.einsum("abcd,bd->ac", vs, rho, optimize=True) + np.einsum("abcd,bd->ac", vo, rho, optimize=True)
        so, ss = square(vo).astype(complex), square(vs)/2 + 0j
        if rho is not None:
            block = lambda v: v - np.tensordot(rho.T, v, axes=(1, 0)) - np.tensordot(rho.T, v, axes=(1, 1)).transpose(1, 0, 2, 3)     # occupied states
            so, ss = square(block(vo)), square(block(vs))/2
        so = so + np.kron(f, one) + np.kron(one, f)/2
        creator = np.einsum("bk,cp->bckp", f, one)
        w1, w2, cross = creator/2, 0, None
        if rho is not None:
            r = lambda v, order: np.einsum(order, v, rho, optimize=True)
            w1 = w1 + r(vs, "pbcd,kd->bckp") - r(vs, "bqkc,qp->bckp")
            w2 = r(vo, "bpdc,kd->bckp") - r(vo, "bqkc,qp->bckp")
            cross = square(r(vo, "bpcd,kd->bckp") - r(vo, "bqck,qp->bckp"))
            w2 = square(w2)
        self.parts = rho, total, so, ss, square(w1), w2, cross

    def contraction(self, y, rho):
        """The contraction of the terms of rank 3 with rho as a matrix x[i, m]."""
        w = np.einsum("lo,loim->im", rho, y, optimize=True)
        return w + w.T

    def lead(self, x):
        """The term of -i B_2 V with one contraction, where B_2 contains the matrix x."""
        N = self.N
        a = (self.lead_s @ x).reshape((N,)*4)                                         # x[p, m] v(p k; i j)
        b = (self.lead_o @ x.T).reshape((N,)*4).transpose(0, 3, 1, 2)                 # x[i, n] v(k n; j m)
        return 1j*(a + b - b.transpose(0, 2, 1, 3))

    def derivative(self, x, y):
        rho, total, so, ss, w1, w2, cross = self.parts
        N = self.N
        pair = -1j*(self.t @ x + x @ self.t.T + np.einsum("abcd,ab->cd", self.vo, x, optimize=True))
        lead_0 = self.lead(x)
        blocks = self.blocks(total, "in")

        def right(z, matrix):
            """z[(rows), (pair)] matrix for z with the pair in the last two indices."""
            z, out = z.reshape(N*N, N*N), np.zeros((N*N, N*N), complex)
            for r, c in blocks:
                out[np.ix_(r, c)] = z[np.ix_(r, c)] @ matrix[np.ix_(c, c)]
            return out.reshape((N,)*4)

        def left(matrix, z):
            z, out = z.reshape(N*N, N*N), np.zeros((N*N, N*N), complex)
            for r, c in blocks:
                out[np.ix_(r, c)] = matrix[np.ix_(r, r)] @ z[np.ix_(r, c)]
            return out.reshape((N,)*4)
        # the pair (i, m) with the rest (k, j)
        half = -1j*right(y.transpose(0, 2, 1, 3), so).transpose(0, 2, 1, 3) + 1j*left(w1, y)
        z = -1j*right(y.transpose(0, 3, 1, 2), ss).transpose(0, 2, 3, 1)
        if rho is None:
            return pair, z + half - half.transpose(0, 2, 1, 3) + lead_0
        half = half - 1j*left(cross, y).transpose(0, 1, 3, 2)
        z = z + 1j*left(w2, y.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)
        z = z + half - half.transpose(0, 2, 1, 3) + lead_0 + self.lead(self.contraction(y, rho))
        saved = self.parts
        self.parts = self.free
        vacuum = self.derivative(x, y)[1]
        self.parts = saved
        return pair - self.contraction(z - vacuum, rho)/2, z

    def set(self, rho, total):
        """field for rho, together with the matrices without a field, which are kept."""
        if not hasattr(self, "free") or self.free[1] != total:
            self.field(None, total)
            self.free = self.parts
        if rho is not None:
            self.field(rho, total)
        else:
            self.parts = self.free

    # comparison with the tensors of separate_field.py -------------------------------------------------------------------

    def matrix(self, bra):
        """x[i, m] from the bra <0| B with the index of the pairs of S."""
        s, x = np.array(self.S.sets[2]), np.zeros((self.N, self.N), complex)
        for (u, v), z in zip(s[np.flatnonzero(bra)], bra[np.flatnonzero(bra)]):
            if self.species[u] == 0:
                x[self.orbital[u], self.orbital[v]] = z
            else:
                x[self.orbital[v], self.orbital[u]] = -z
        return x

    def tensors(self, x, y):
        """The tensors of rank 2 and 3 in the convention of separate_field.py."""
        sp_, orb = self.species, self.orbital
        s = np.array(self.S.sets[2])
        mixed = sp_[s[:, 0]] != sp_[s[:, 1]]
        first = sp_[s[:, 0]] == 0
        two = np.where(mixed, np.where(first, x[orb[s[:, 0]], orb[s[:, 1]]], -x[orb[s[:, 1]], orb[s[:, 0]]]), 0)
        s = np.array(self.S.sets[3])
        three = np.zeros((len(self.modes), len(s)), complex)
        for n, (a, b, c) in enumerate(s.tolist()):
            kinds = sp_[[a, b, c]]
            if kinds.sum() in (0, 3):
                continue
            other = [q for q in range(3) if np.sum(kinds == kinds[q]) == 1][0]
            i, j = [z for q, z in enumerate((a, b, c)) if q != other]
            sign = (-1)**(2 - other)*(1 if sp_[i] == 0 else -1)
            for k in np.flatnonzero(sp_ == sp_[i]):
                three[k, n] = sign*y[orb[k], orb[i], orb[j], orb[(a, b, c)[other]]]
        return {2: sp.csr_matrix(two[None, :]), 3: sp.csr_matrix(three)}


class FastPairFields:
    """The correlator of PairFields for one source and the rank 3 with PairRankThree, without the tensors in the space of all modes."""

    def __init__(self, T, F_K):
        p, d = T.p, T.p.modes_per_radius
        modes = [j for j in range(p.n_modes) if j % 4 < 2]
        index = {j: i for i, j in enumerate(modes)}
        terms = [t for t in one_body_terms(p) if t.cre[0] in index] + interaction_terms(p, T.c, ((0, 1),))
        S = SparseSectors([t._replace(cre=tuple(index[j] for j in t.cre), ann=tuple(index[j] for j in t.ann)) for t in terms], len(modes), 2)
        self.engine = R = PairRankThree(S, modes, p)
        N, o, pairs = R.N, orbitals(p.l_max), T.deuterons()
        k = (p.l_max + 1)**2

        def bras(K, M):
            """x[i, m] at each radius of the pair, as an array (radius, i, m)."""
            out = np.zeros((p.n_r, p.n_r, k, p.n_r, k))
            for i, (a, x) in enumerate(o):
                for j, (b, y) in enumerate(o):
                    if x + y == M and abs(a - b) <= K <= a + b:
                        out[:, :, i, :, j] = cg(a, x, b, y, K, M)*pairs[K, a, b].transpose(2, 0, 1)
            return out.reshape(p.n_r, N, N)
        self.first, self.second, self.weight, self.total = [], [], [], []
        source = np.zeros((N*N, N*N))
        for K in range(2*p.l_max + 1):
            for M in range(-K, K + 1):
                x, y = bras(K, M), bras(K, -M)
                if not x.any():
                    continue
                x = (-1)**M*np.tensordot(F_K[K].T, x, axes=(1, 0))
                source += x.reshape(p.n_r, -1).T @ y.reshape(p.n_r, -1)
                if M >= 0:
                    for r in range(p.n_r):
                        self.first.append(x[r])
                        self.second.append(y[r])
                        self.weight.append(1 if M == 0 else 2)
                        self.total.append((M, K % 2))
        source = source.reshape((N,)*4).transpose(0, 2, 1, 3)           # (i, j, m, n) for the pairs (i, m) and (j, n)
        source = source - source.transpose(1, 0, 2, 3)
        self.source = source - source.transpose(0, 1, 3, 2)
        h = np.kron(R.t, np.eye(N)) + np.kron(np.eye(N), R.t) + R.vo.reshape(N*N, N*N)
        self.levels = np.linalg.eigh(h)

    def evolved(self, x, t):
        e, u = self.levels
        return (((x.ravel() @ u)*np.exp(-1j*e*t)) @ u.T).reshape(x.shape)

    def value(self, a, x, y):
        """<0| A B O^dag |0> for the bra a of A and the tensors of B."""
        z = -np.einsum("imkn,im->kn", self.source.transpose(0, 2, 1, 3), x, optimize=True)
        z = z + np.tensordot(y, self.source, axes=((1, 2, 3), (0, 1, 2)))               # both species, each with the factor 1/2
        return np.sum(a*z)

    def run(self, a, field, dt, n_steps, every):
        """The contribution of the term a to the correlator at the times k every dt."""
        R, N = self.engine, self.engine.N
        density = lambda x: x @ x.conj().T/np.sum(np.abs(x)**2)
        M, parity = self.total[a]
        zero = np.zeros((N,)*4, complex)
        jobs = [[(-M, parity), self.second[a].astype(complex), zero, self.first[a]]]
        if field == "both":
            jobs.append([(M, parity), self.first[a].astype(complex), zero, self.second[a]])
        out = []
        for i in range(n_steps + 1):
            if i % every == 0:
                first = jobs[1][1] if field == "both" else self.evolved(self.first[a], i*dt)
                out.append(self.weight[a]*self.value(first, jobs[0][1], jobs[0][2]))
            if i == n_steps:
                break
            for job in jobs:
                total, x, y, other = job
                R.set(None if field == "none" else density(self.evolved(other, (i + 0.5)*dt)), total)
                k1 = R.derivative(x, y)
                k2 = R.derivative(x + dt/2*k1[0], y + dt/2*k1[1])
                k3 = R.derivative(x + dt/2*k2[0], y + dt/2*k2[1])
                k4 = R.derivative(x + dt*k3[0], y + dt*k3[1])
                job[1], job[2] = (z + dt/6*(b + 2*c + 2*d + e) for z, b, c, d, e in zip((x, y), k1, k2, k3, k4))
        return np.array(out)

    def correlator(self, field, dt, n_steps, every, map=map):
        use = [a for a in range(len(self.first)) if np.abs(self.first[a]).max() > 1e-12]
        total = sum(map(_run_fast, [(self, a, field, dt, n_steps, every) for a in use]))
        return total/total[0]


def _run_fast(job):
    return job[0].run(*job[1:])
