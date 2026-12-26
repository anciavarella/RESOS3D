"""Neutron-deuteron correlators of the quartet channel from separately evolved operators c(t) with weight 3, in a basis with a fixed total angular momentum.

The operator O_k = sum D(x) c(y) contains a pair D = c c and the operator c of the other neutron. The product <0| D(t) is exact, since the operators c(t) of the pair require at most the rank 2.
The operator c(t) of the other neutron acts on two nucleons, so that it contains terms up to the rank 3 (weight 5), and it is exact with this weight. If the terms of rank 3 are deleted, c(t) contains
only the interaction of its nucleon with one nucleon of the pair at a time. For the nucleons 1 and 2 of the pair and the nucleon 3 this gives

    <0| O(t) = <F| W(t),    W(t) = exp(-i H_12 t) exp(i H_0 t) [exp(-i H_13 t) + exp(-i H_23 t) - exp(-i H_0 t)],

where H_0 contains the one-body terms and H_ij = H_0 + V_ij, and V_ij contains the contact interaction and the penalty of one pair. The exact result is W = exp(-i H t). Therefore, the correlator with this truncation is
obtained from evolutions in which one pair interacts, without the tensors of c(t). They are computed from the levels of two nucleons and have no error of a Trotter step. The states have total orbital angular momentum zero (exact3b.py).

This module gives the error of the truncation at the lattice sizes that are required for scattering. It is compared with the operators of separate_field.py at a small size.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .angular import orbitals, w3j
from .basis import HBARC
from .exact3b import SWAP_23
from .hamiltonian import one_body_terms
from .nd_estimator import lanczos
from .nd_propagation import NEUTRON, PROTON, exact_correlators, interaction_terms
from .operator_product import Operator, State, collect
from .separate_field import SparseSectors, cluster, fast_derivative


class SeparateQuartet:
    """The evolutions for the basis, the sources, and the couplings of a NeutronDeuteron N.

    sources is an array with the index (k, state) of other sources, for example the states of extended_pairs (a pair with the wavefunction of the deuteron). By default the sources of N are used.
    """

    def __init__(self, N, sources=None):
        self.p, self.T = N.p, N.T
        self.sources = N.sources if sources is None else np.asarray(sources)
        p, T = self.p, self.T
        h = T.hop*(np.eye(p.n_r, k=1) + np.eye(p.n_r, k=-1))
        self.radial = [h + np.diag(T.diag_n + HBARC**2/(2*p.m_n)*x*(x + 1)/T.r**2) for x in range(p.l_max + 1)]
        self.levels, self._pairs = [np.linalg.eigh(x) for x in self.radial], {}
        self.perm = T.perm_t[2]                 # exchange of the nucleons 2 and 3

    # states with the index (source, t, s, n1, n2, n3) ----------------------------------------------------

    def unpack(self, v):
        return np.moveaxis(np.asarray(v).reshape((-1,) + self.T.shape), (4, 5), (1, 2)).astype(complex)

    def antisymmetric(self):
        """The antisymmetric parts of the sources."""
        return self.unpack([self.T.antisymmetrize(v) for v in self.sources])

    def one_body(self, X, t):
        """exp(-i H_0 t) X."""
        U = np.array([(u*np.exp(-1j*e*t)) @ u.T for e, u in self.levels])[self.T.t.T]
        N, s = self.p.n_r, X.shape
        X = (U[0][None, :, None] @ X.reshape(s[:3] + (N, N*N))).reshape(s)
        X = U[1][None, :, None, None] @ X
        return X @ U[2].transpose(0, 2, 1)[None, :, None, None]

    def pair_levels(self, L, contact):
        """The levels of H_12 for the angular momentum L of the pair, as a list of (projection, energies, eigenvectors) for the two symmetries under the exchange of the nucleons.

        The rows of the projections are the products (t, n1, n2) of the states of member[0, offset[L]:offset[L + 1]]. The contact interaction acts only in the symmetric states.
        """
        if (L, contact) not in self._pairs:
            T, N = self.T, self.p.n_r
            m, g = T.member[0, T.offset[L]:T.offset[L + 1]], T.g[T.offset[L]:T.offset[L + 1]]
            one, n, position = sp.identity(N, format="csr"), np.arange(N), {int(u): i for i, u in enumerate(m)}
            partner = np.array([position[int(T.perm_t[1][u])] for u in m])
            index = np.arange(len(m)*N*N).reshape(len(m), N, N)
            swapped, size = index[partner].transpose(0, 2, 1).ravel(), index.size
            radial = [sp.csr_matrix(x) for x in self.radial]
            h = sp.block_diag([sp.kron(radial[a], one) + sp.kron(one, radial[b]) for a, b in T.t[m][:, :2].tolist()], format="csr")
            use = np.isin(T.rows[0], m)
            cosine = sp.csr_matrix((T.vals[0][use], ([position[int(x)] for x in T.rows[0][use]], [position[int(x)] for x in T.cols[0][use]])), shape=(len(m),)*2)
            h = h + 2*T.trap*sp.kron(cosine, sp.diags(np.outer(T.r, T.r).ravel(), format="csr"))
            if contact:
                pair = sp.csr_matrix((np.repeat(g, N), (index[:, n, n].ravel(), np.tile(n, len(m)))), shape=(size, N))
                h = h + pair @ sp.diags(T.contact[0, L]) @ pair.T
            out = []
            for sign in (1, -1):
                if contact and sign < 0:
                    out.append(self.pair_levels(L, False)[1])
                    continue
                first = np.flatnonzero(np.arange(size) <= swapped - (sign < 0))
                basis = sum(x*sp.csr_matrix((np.ones(len(first)), (i, np.arange(len(first)))), shape=(size, len(first))) for x, i in ((1, first), (sign, swapped[first])))
                basis = basis @ sp.diags(1/np.sqrt(np.asarray(basis.multiply(basis).sum(axis=0)).ravel()))
                out.append((basis, *np.linalg.eigh((basis.T @ h @ basis).toarray())))
            self._pairs[L, contact] = out
        return self._pairs[L, contact]

    def exchange(self, X):
        """Exchange of the nucleons 2 and 3 without the sign of the fermions."""
        return np.einsum("su,ktuabc->ktsacb", SWAP_23, X[:, self.perm])

    def pair_evolution(self, X, times, contact=True):
        """exp(-i H_12 t) X at the times, as a generator. The contact interaction acts only for the isospin zero of the pair (s = 0)."""
        q, N, parts = len(X), self.p.n_r, []
        for L in range(self.p.l_max + 1):
            m = self.T.member[0, self.T.offset[L]:self.T.offset[L + 1]]
            for s in (0, 1):
                x = X[:, m, s].transpose(1, 2, 3, 0, 4).reshape(-1, q*N)
                parts.append((L, m, s, [(b, e, u, u.T @ (b.T @ x)) for b, e, u in self.pair_levels(L, contact and s == 0)]))
        for t in times:
            Y = np.empty_like(X)
            for L, m, s, blocks in parts:
                w, v = self.levels[L]
                y = sum(b @ (u @ (np.exp(-1j*e*t)[:, None]*x)) for b, e, u, x in blocks).reshape(len(m), N, N, q, N)
                Y[:, m, s] = (y @ ((v*np.exp(-1j*w*t)) @ v.T)).transpose(3, 0, 1, 2, 4)
            yield Y

    # correlators with the index (time, sink, source) ----------------------------------------------------------------------

    def truncated(self, times):
        """The full correlator with weight 3, and the disconnected correlator with the contact interaction only in the pair and the same truncation of the penalty."""
        S, A = self.unpack(self.sources), self.antisymmetric()
        q, full, disc = len(S), [], []
        flat = lambda X: X.reshape(q, -1)
        steps = zip(times, self.pair_evolution(S, times), self.pair_evolution(A, times), self.pair_evolution(self.exchange(S), times, False))
        for t, a, u, v in steps:
            # exp(-i H_13 t) A = -P_23 exp(-i H_12 t) A for an antisymmetric A, and H_23 gives the same contribution
            back = flat(self.exchange(self.one_body(a, -t)))
            full.append(3*(-2*back @ flat(u).T - flat(a) @ flat(A).T))
            disc.append(2*back @ flat(v).T - flat(a) @ flat(S).T)
        return np.array(full), np.array(disc)

    def states(self, times):
        """The antisymmetric part of <F| W(t) at the times, i.e. the state <0| O(t) with weight 3, as a generator."""
        S = self.unpack(self.sources)
        for t, a in zip(times, self.pair_evolution(S, times)):
            back = self.one_body(a, -t)
            z = self.exchange(back)
            u = 2*self.exchange(next(self.pair_evolution(z, [t]))) - a
            v = np.moveaxis(u, (1, 2), (4, 5)).reshape(len(u), -1)
            yield np.array([self.T.antisymmetrize(x.real) + 1j*self.T.antisymmetrize(x.imag) for x in v])

    def half_time(self, times):
        """<0| O(t/2) O^dag(-t/2) |0> with weight 3 for both operators. It requires the state of three nucleons."""
        return np.array([3*x @ x.T for x in self.states(np.asarray(times)/2)])

    def exact(self, times, steps=200):
        """The full and the disconnected correlator without a truncation from the Lanczos recursion."""
        T = self.T
        full = [lanczos(lambda x: T.antisymmetrize(T.apply(x)), T.antisymmetrize(v), self.sources, steps) for v in self.sources]
        disc = [lanczos(lambda x: T.apply(x, 1), v, self.sources, steps) for v in self.sources]
        return tuple(np.array([exact_correlators(c, times, f) for c in x]).transpose(1, 2, 0) for x, f in ((full, True), (disc, False)))


class OperatorQuartet:
    """The same correlators with the tensors of the operators c(t) of separate_field.py, with a cutoff of the rank and a mean field from the pair.

    N is a NeutronDeuteron, and sources has the index (k, state) as in SeparateQuartet, with amplitudes only for the isospin zero of the pair. The modes are those of the proton and the neutron with spin up. For the rank 3 (weight 5) the
    result is exact. The field is the density of the pairs <0| D_ky(t), averaged over the sources k and the modes y of the other neutron, which is invariant under rotations. It contains two nucleons.
    """

    def __init__(self, N, sources=None):
        p, d = N.p, N.p.modes_per_radius
        self.p = p
        self.modes = [j for j in range(p.n_modes) if j % 4 in (PROTON, NEUTRON)]
        index = {j: i for i, j in enumerate(self.modes)}
        terms = [t for t in one_body_terms(p) if t.cre[0] in index] + interaction_terms(p, N.c)
        self.terms = [t._replace(cre=tuple(index[j] for j in t.cre), ann=tuple(index[j] for j in t.ann)) for t in terms]
        self.neutrons = [i for i, j in enumerate(self.modes) if j % 4 == NEUTRON]
        S = self.sectors = SparseSectors(self.terms, len(self.modes), 2)
        o, triples = orbitals(p.l_max), {tuple(x): i for i, x in enumerate(N.T.t.tolist())}
        v = (N.sources if sources is None else np.asarray(sources)).reshape((-1,) + N.T.shape)
        # D[k, y, pair] for the operators sum_y D_ky c_y with D = sum_ab D(a, b) c_a c_b, where a is a proton and b a neutron
        self.pairs = np.zeros((len(v), len(self.neutrons), S.dim[2]))
        for y, i in enumerate(self.neutrons):
            n3, (l3, m3) = self.modes[i]//d, o[self.modes[i] % d//4]
            for a in (j for j in range(len(self.modes)) if self.modes[j] % 4 == PROTON):
                n1, (l1, m1) = self.modes[a]//d, o[self.modes[a] % d//4]
                for l2 in range(abs(l1 - l3), min(p.l_max, l1 + l3) + 1):
                    m2 = -m1 - m3
                    if (l1 + l2 + l3) % 2 or abs(m2) > l2:
                        continue
                    x, t = w3j(l1, l2, l3, m1, m2, m3), triples[l1, l2, l3]
                    for n2 in range(p.n_r):
                        b = index[n2*d + 4*o.index((l2, m2)) + NEUTRON]
                        # the amplitude of <0| c_a c_b on the state c^dag_i c^dag_j |0> with i < j is -1 for a < b
                        self.pairs[:, y, S.index[2][min(a, b), max(a, b)]] += (-1 if a < b else 1)*x*v[:, n1, n2, n3, t, 0]

    def pair_states(self, times):
        """<0| D_ky(t) as an array with the index (time, k, y, pair)."""
        x = self.pairs.reshape(-1, self.pairs.shape[-1])
        use = self._connected(x)
        e, u = np.linalg.eigh(self.sectors.h[2][use][:, use].toarray())
        y = x[:, use] @ u
        out = np.zeros((len(times), *self.pairs.shape), complex)
        for i, t in enumerate(times):
            out[i].reshape(-1, x.shape[1])[:, use] = (y*np.exp(-1j*e*t)) @ u.T
        return out

    def _connected(self, x):
        _, block = connected_components(self.sectors.h[2], directed=False)
        return np.flatnonzero(np.isin(block, block[np.abs(x).max(axis=0) > 0]))

    def density(self, pairs):
        """The average density of the pairs with the index (k, y, pair), normalized to two nucleons."""
        x = pairs.reshape(-1, pairs.shape[-1])
        a = np.array([(self.sectors.c[2][l] @ x.T) for l in range(len(self.modes))])
        rho = np.einsum("lsi,osi->lo", a, a.conj())
        return 2*rho/np.trace(rho).real

    def correlator(self, field, dt, n_steps, every=1, rank=2):
        """The full correlator with the index (time, sink, source) at the times k every dt, for the field True or False.

        By the symmetry under rotations only the operators c_y with m = 0 are evolved, with the weight 2 l + 1. The rank 3 requires sectors with three nucleons and is exact.
        """
        S, half, n_modes = self.sectors, self.pair_states(dt/2*np.arange(2*n_steps + 1)), len(self.modes)
        o, d = orbitals(self.p.l_max), self.p.modes_per_radius
        l, m = np.array([o[self.modes[i] % d//4] for i in self.neutrons]).T
        use, source = np.flatnonzero(m == 0), []
        for D in self.pairs:
            parts = [Operator(S, cluster(S, (i,), 1)).on_bra(self._state(D[j])) for j, i in enumerate(self.neutrons) if np.any(D[j])]
            source.append(collect(np.concatenate([s.sets for s in parts]), np.concatenate([s.values for s in parts]), n_modes))
        if rank == 2:
            R = RankTwo(S)
            x, tensors = [R.start(self.neutrons[j]) for j in use], R.tensors
        else:
            x, tensors = [cluster(S, (self.neutrons[j],), rank) for j in use], lambda y: y
        out = []

        def measure(i):
            c = np.zeros((len(self.pairs),)*2, complex)
            for j, y in zip(use, x):
                op = Operator(S, tensors(y))
                for q, s in enumerate(source):
                    ket = op.on_ket(s)
                    c[:, q] += (2*l[j] + 1)*half[2*i][:, j][:, [S.index[2][tuple(z)] for z in ket.sets.tolist()]] @ ket.values
            out.append(c)

        def add(y, h, z):
            return {r: y[r] + h*z[r] for r in y}
        measure(0)
        for i in range(n_steps):
            if rank == 2:
                R.set_field(self.density(half[2*i + 1]) if field else None)     # at the center of the step
                derivative = R.derivative
            else:
                derivative = lambda y: fast_derivative(S, y, rank)
            for j, y in enumerate(x):
                k1 = derivative(y)
                k2 = derivative(add(y, dt/2, k1))
                k3 = derivative(add(y, dt/2, k2))
                k4 = derivative(add(y, dt, k3))
                for h, k in ((dt/6, k1), (dt/3, k2), (dt/3, k3), (dt/6, k4)):
                    y = add(y, h, k)
                x[j] = y
            if (i + 1) % every == 0:
                measure(i + 1)
        return np.array(out)

    def _state(self, amplitudes):
        use = np.flatnonzero(amplitudes)
        return State(np.array(self.sectors.sets[2])[use], amplitudes[use])


class RankTwo:
    """The equation of motion of c(t) = sum_p x1[p] c_p + (1/2) sum x2[k, p, q] c^dag_k c_q c_p with the mean field, as in fast_derivative of separate_field.py for the rank 2, for arrays with all modes.

    v[a, b, c, d] is the antisymmetric interaction (1/4) sum v c^dag_a c^dag_b c_d c_c, and rho[l, o] = <c^dag_l c_o>. The tensor z of the terms of rank 3 with one contraction with rho is written explicitly.
    """

    def __init__(self, sectors):
        self.S, self.N = sectors, len(sectors.sets[1])
        self.pairs = np.array(sectors.sets[2]).T
        N, w = self.N, sectors.interaction.tocoo()
        (a, b), (c, d) = self.pairs[:, w.row], self.pairs[:, w.col]
        parts = [(s1*s2*w.data, *k, *m) for s1, k in ((1, (a, b)), (-1, (b, a))) for s2, m in ((1, (c, d)), (-1, (d, c)))]
        self.v, a, b, c, d = (np.concatenate(x) for x in zip(*parts))
        self.index = a, b, c, d
        self.pp = self._matrix(self.v, c*N + d, a*N + b)            # (cd | ab)
        self.t = sectors.h[1].toarray()
        self.set_field(None)

    def _matrix(self, values, rows, cols):
        return sp.csr_matrix((values, (rows, cols)), shape=(self.N**2,)*2)

    def set_field(self, rho):
        self.rho = rho
        if rho is not None:
            a, b, c, d = self.index
            N = self.N
            self.u = np.bincount(a*N + c, self.v*rho[b, d].real, N*N) + 1j*np.bincount(a*N + c, self.v*rho[b, d].imag, N*N)
            self.u = self.u.reshape(N, N)
            if not hasattr(self, "ph"):
                self.ph = self._matrix(self.v, b*N + c, a*N + d)        # (bc | pd) with p = a
                self.hp = self._matrix(self.v, a*N + d, c*N + b)        # (ad | kb) with k = c

    def start(self, j):
        x = {1: np.zeros(self.N, complex), 2: np.zeros((self.N,)*3, complex)}
        x[1][j] = 1
        return x

    def tensors(self, x):
        return {1: sp.csr_matrix(x[1][None, :]), 2: sp.csr_matrix(x[2][:, self.pairs[0], self.pairs[1]])}

    def derivative(self, x):
        N, x1, x2 = self.N, x[1], x[2]
        rho, f, flat = self.rho, self.t if self.rho is None else self.t + self.u, x2.reshape(N, N*N)
        first, two = x1, x2/2
        if rho is not None:
            first = first + np.einsum("kps,ks->p", x2, rho)
            two = two - x2 @ rho.T
        y = (self.pp @ (-1j*two.reshape(N, N*N)).T).T.reshape(N, N, N)
        y += 1j*(f @ flat).reshape(N, N, N)
        g = -1j*(f.T @ x2)                      # g[k, p, q], and the antisymmetric part is added
        # term of the interaction with c_x(p) alone
        a, b, c, d = self.index
        z = -1j*first[a]*self.v
        lead = (np.bincount(b*N*N + c*N + d, z.real, N**3) + 1j*np.bincount(b*N*N + c*N + d, z.imag, N**3)).reshape(N, N, N)
        y += lead
        if rho is not None:
            r = np.einsum("kps,kd->pds", x2, rho, optimize=True).reshape(N*N, N)
            g += 1j*(self.ph @ r).reshape(N, N, N)
            r = (x2 @ rho.T).transpose(0, 2, 1).reshape(N*N, N)
            g -= 1j*(self.hp @ r).reshape(N, N, N).transpose(0, 2, 1)
        y += g - g.transpose(0, 2, 1)
        d1 = -1j*(x1 @ self.t)
        if rho is not None:                     # P_2 exp(C) and exp(-C) give half of the contraction of z with the opposite sign
            d1 -= np.einsum("kps,ks->p", y - self._vacuum(x), rho)/2
        return {1: d1, 2: y}

    def _vacuum(self, x):
        rho, self.rho = self.rho, None
        try:
            return self.derivative(x)[2]
        finally:
            self.rho = rho
