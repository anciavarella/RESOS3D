"""Separately evolved products of annihilation operators with a cutoff of the rank and a mean field for the removed ranks.

The operator O = X_1 X_2 ... is a product of clusters, and each cluster X is a product of g operators c. The evolved cluster is

    X(t) = sum_r sum_{K, M} x_r[K, M] c^dag_K c_M,

where K contains r - g modes and M contains r modes, and r is the rank. The tensor x_r is stored as a matrix with one row for each set K and one
column for each set M. The operators are ordered such that <K| c^dag_K c_M |M> = 1. The commutator with an interaction of
k nucleons generates terms with a rank that is larger by up to k - 1. Terms above the largest rank R are removed.

Normal ordering with respect to a determinant with the density rho[l, o] = <c^dag_l c_o> is the map exp(-C) on the tensors, with
(C x)[K, M] = sum_lo x[K l, M o] rho[l, o]. The removal of the terms above R in this order is therefore exp(-C) P_R exp(C), where P_R is
the projector on r <= R. The parts of the removed terms with contractions remain as terms with r <= R. For rho = 0 they are deleted.

The cluster j acts on the bra <0| X_1(t) ... X_{j-1}(t) with n nucleons. Terms with r > n + g give zero on it, so that
the first clusters are exact if R >= n + g, and no field is used for these terms. The fields are

vacuum     rho = 0
state      density of the bra with the preceding clusters, computed from its amplitudes
separate   sum of the densities of <0| X_i(t) for the preceding clusters i. It does not require the state of the preceding nucleons.

The evolution is continuous in time (fourth order Runge-Kutta). The product is evaluated here as a vector in the space of A nucleons, which limits
this module to small bases. It tests the truncation and does not avoid the state of A nucleons.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .basis import HBARC
from .contractions import Fixed, Space

FIELDS = ("vacuum", "state", "separate")


class Sectors:
    """The sets of modes, the operators c, and the Hamiltonian for up to n_max nucleons in n_modes modes."""

    sparse = False

    def __init__(self, terms, n_modes, n_max):
        self.n_modes, self.n_max, self.terms = n_modes, n_max, terms
        self.sets = [list(combinations(range(n_modes), k)) for k in range(n_max + 1)]
        self.index = [{x: i for i, x in enumerate(s)} for s in self.sets]
        self.dim = [len(s) for s in self.sets]
        self.c = [None] + [self._annihilators(k) for k in range(1, n_max + 1)]
        self.body = max(len(t.cre) for t in terms)
        by_ann = {}
        for t in terms:
            by_ann.setdefault(t.ann, []).append((t.cre, t.coef))
            if not t.diagonal:
                by_ann.setdefault(t.cre, []).append((t.ann, t.coef))
        self.h = [self._hamiltonian(by_ann, k) for k in range(n_max + 1)]
        self._lift, self._split = {}, {}

    def _annihilators(self, k):
        """<K| c_j |M> for all modes j, where M contains k modes."""
        out = [([], [], []) for _ in range(self.n_modes)]
        for m, x in enumerate(self.sets[k]):
            for q, j in enumerate(x):
                for a, b in zip(out[j], ((-1)**q, self.index[k - 1][x[:q] + x[q + 1:]], m)):
                    a.append(b)
        return [sp.csr_matrix((v, (r, c)), shape=(self.dim[k - 1], self.dim[k])) for v, r, c in out]

    def _hamiltonian(self, by_ann, k):
        val, row, col = [], [], []
        for j, s in enumerate(self.sets[k]):
            for n in range(1, min(k, self.body) + 1):
                for ann in combinations(s, n):
                    rest = [x for x in s if x not in ann]
                    sign = sum(s.index(x) - i for i, x in enumerate(ann))
                    for cre, coef in by_ann.get(ann, ()):
                        if any(x in rest for x in cre):
                            continue
                        new = sorted(rest + list(cre))
                        val.append(coef*(-1)**(sign + sum(new.index(x) - i for i, x in enumerate(cre))))
                        row.append(self.index[k][tuple(new)])
                        col.append(j)
        return sp.csr_matrix((val, (row, col)), shape=(self.dim[k],)*2)

    def commutator(self, g, m, k):
        """i [H, X] between k and k - g nucleons, where m is the matrix of X between them."""
        return 1j*(self.h[k - g] @ m - (self.h[k].T @ m.T).T)

    def lifts(self, g, x, r, top):
        """Matrices of the terms x of rank r between k and k - g nucleons for k = r, ..., top."""
        out = {r: x}
        for k in range(r + 1, top + 1):
            if (g, k) not in self._lift:
                self._lift[g, k] = (-1)**g*sum(sp.kron(self.c[k - g][j].T, self.c[k][j].T, format="csr") for j in range(self.n_modes))
            x = (self._lift[g, k] @ x.ravel()).reshape(self.dim[k - g], self.dim[k])/(k - r)
            out[k] = x
        return out

    def contract(self, g, x, r, rho):
        """(C x) for the terms x of rank r > g. The result has the rank r - 1."""
        k = r - g
        out = np.zeros((self.dim[k - 1], self.dim[r - 1]), complex)
        for l in range(self.n_modes):
            o = np.flatnonzero(np.abs(rho[l]) > 1e-14)
            if len(o):
                b = sum(rho[l, q]*self.c[r][q] for q in o)
                out += (-1)**g*(b @ (self.c[k][l] @ x).T).T
        return out

    def split(self, n, k):
        """Rows (rest, K, state, sign) with |state> = sign c^dag_K |rest> for all sets K with k of the n modes of a state."""
        if (n, k) not in self._split:
            rows = []
            for i, x in enumerate(self.sets[n]):
                for pos in combinations(range(n), k):
                    rest = tuple(x[q] for q in range(n) if q not in pos)
                    rows.append((self.index[n - k][rest], self.index[k][tuple(x[q] for q in pos)], i, (-1)**(sum(pos) - k*(k - 1)//2)))
            self._split[n, k] = np.array(rows).T
        return self._split[n, k]

    def multiply(self, g, psi, n, x):
        """Amplitudes of <psi| X, where <psi| contains n nucleons and x is the dictionary of the tensors of X."""
        out = np.zeros(self.dim[n + g], complex)
        for r, v in x.items():
            k = r - g
            if k > n:
                continue
            rest, K, state, sign = self.split(n, k)
            a = sp.csr_matrix((psi[state]*sign, (rest, K)), shape=(self.dim[n - k], self.dim[k])) @ v
            a = a.toarray() if self.sparse else a
            rest, M, state, sign = self.split(n + g, r)
            z = a[rest, M]*sign
            out += np.bincount(state, z.real, len(out)) + 1j*np.bincount(state, z.imag, len(out))
        return out

    def density(self, psi, n):
        """<psi| c^dag_l c_o |psi>/<psi|psi> for the bra <psi| with the amplitudes psi."""
        a = np.array([self.c[n][l] @ psi for l in range(self.n_modes)])
        return a @ a.conj().T/np.vdot(psi, psi).real


class SparseSectors(Sectors):
    """The same operations with sparse matrices for the tensors, which contain mostly zeros since the quantum numbers are conserved."""

    sparse = True

    @property
    def interaction(self):
        """The tensor of the two-body terms of the Hamiltonian."""
        if not hasattr(self, "_v"):
            v = (self.h[2] - self.lifts(0, self.h[1], 1, 2)[2]).tocsr()
            v.data[np.abs(v.data) < 1e-13*np.abs(v.data).max(initial=0)] = 0
            v.eliminate_zeros()
            self._v = v
        return self._v

    @property
    def space(self):
        if not hasattr(self, "_space"):
            self._space = Space(self.n_modes, self.n_max, self.terms)
            self.one_body, self.two_body = Fixed(self._space, 1, 1, self.h[1]), Fixed(self._space, 2, 2, self.interaction)
        return self._space

    def commutator(self, g, m, k):
        return 1j*(self.h[k - g] @ m - m @ self.h[k]).tocsr()

    def lifts(self, g, x, r, top):
        out = {r: x}
        for k in range(r + 1, top + 1):
            x = sum(self.c[k - g][j].T @ (x @ self.c[k][j]) for j in range(self.n_modes)).tocsr()*((-1)**g/(k - r))
            out[k] = x
        return out

    def contract(self, g, x, r, rho):
        k = r - g
        out = sp.csr_matrix((self.dim[k - 1], self.dim[r - 1]), dtype=complex)
        for l in range(self.n_modes):
            o = np.flatnonzero(np.abs(rho[l]) > 1e-14)
            if len(o):
                out = out + (-1)**g*((self.c[k][l] @ x) @ sum(rho[l, q]*self.c[r][q] for q in o).T)
        return out.tocsr()


def cluster(sectors, modes, rank):
    """Tensors of c_{modes[0]} c_{modes[1]} ... with zeros for the larger ranks."""
    g, order = len(modes), sorted(modes)
    x = {r: np.zeros((sectors.dim[r - g], sectors.dim[r]), complex) for r in range(g, rank + 1)}
    x[g][0, sectors.index[g][tuple(order)]] = round(np.linalg.det(np.eye(g)[[order.index(q) for q in modes[::-1]]]))
    return {r: sp.csr_matrix(v) for r, v in x.items()} if sectors.sparse else x


def derivative(sectors, g, x, rank, top, rho):
    """dX/dt with the terms between rank and top replaced by their contractions with rho."""
    total = {k: 0 for k in range(g, top + 1)}
    for r, v in x.items():
        for k, m in sectors.lifts(g, v, r, top).items():
            total[k] = total[k] + m
    d = {k: sectors.commutator(g, m, k) for k, m in total.items()}
    for r in range(g, top + 1):         # the terms of rank r without the action of those of lower rank
        for k, m in sectors.lifts(g, d[r], r, top).items():
            if k > r:
                d[k] = d[k] - m
    kept = {}
    for r in range(rank + 1, top + 1):          # P_R exp(C)
        z = d.pop(r)
        for n in range(1, r - g + 1 if rho is not None else 1):
            z = sectors.contract(g, z, r - n + 1, rho)/n
            if r - n <= rank:
                kept[r - n] = kept.get(r - n, 0) + z
    for r, z in kept.items():           # exp(-C)
        d[r] = d[r] + z
        for n in range(1, r - g + 1):
            z = -sectors.contract(g, z, r - n + 1, rho)/n
            d[r - n] = d[r - n] + z
    return d


def orbital(sectors, amplitudes, rank):
    """Tensors of sum_j v_j c_j for the dictionary {j: v_j}, with zeros for the larger ranks."""
    parts = [(v, cluster(sectors, (j,), rank)) for j, v in amplitudes.items()]
    return {r: sum(v*x[r] for v, x in parts) for r in parts[0][1]}


def remove_small(x, delta):
    """The sparse tensors x without the coefficients with a magnitude below delta."""
    out = {}
    for r, v in x.items():
        v = v.tocsr().copy()
        v.data[np.abs(v.data) < delta] = 0
        v.eliminate_zeros()
        out[r] = v
    return out


def orbitals_of(rho):
    """Eigenvalues n_i and eigenvectors u_i with rho[l, o] = sum_i n_i u_i[l] conj(u_i[o]), which do not mix modes that are not connected by rho."""
    n_blocks, block = connected_components(sp.csr_matrix(np.abs(rho) > 1e-14), directed=False)
    out = []
    for k in range(n_blocks):
        m = np.flatnonzero(block == k)
        e, u = np.linalg.eigh(rho[np.ix_(m, m)])
        for i in np.flatnonzero(np.abs(e) > 1e-13):
            v = np.zeros(len(rho), complex)
            v[m] = u[:, i]
            out.append((e[i], v))
    return out


def contracted_top(sectors, x, rank, rho, pattern, out):
    """Add C z to the values out of a pattern for the terms z of rank + 1 in i [H, X], where x is the tensor of X with the largest rank and X contains one more c than c^dag.

    z contains one contraction of the two-body interaction V with x, and C is the contraction of two of the remaining operators with rho. For every eigenvector u of rho with the eigenvalue n and
    a = sum_l u_l c_l, the contraction is -n {[a, z], a^dag}, which is distributed over V and X. The result contains no tensor with a rank above that of x:

        C z = i ([F, X] + [V, C x]) - i sum_u n ([[a, V], {X, a^dag}] + [[V, a^dag], {a, X}]),

    where F = sum_u n {[a, V], a^dag} is the mean field, and only the terms with one contraction are taken in each commutator.
    """
    space, v, c = sectors.space, sectors.interaction, sectors.c
    fock = sp.csr_matrix((sectors.n_modes,)*2, dtype=complex)

    def add(a, p, q, y, factor):
        space.add_commutator(a, p, q, y, 1, 1j*factor, pattern, out)

    for n, u in orbitals_of(rho):
        a = [None] + [sum(u[j]*c[k][j] for j in np.flatnonzero(u)).tocsr() for k in range(1, max(rank, 2) + 1)]
        v_a = (a[2] @ v).tocsr()
        fock = fock + n*(v_a @ a[2].conj().T)
        add(Fixed(space, 1, 2, v_a), rank - 1, rank - 1, x @ a[rank].conj().T, -n)
        if rank > 1:
            add(Fixed(space, 2, 1, v @ a[2].conj().T), rank - 2, rank, a[rank - 1] @ x, -n)
    add(Fixed(space, 1, 1, fock), rank - 1, rank, x, 1)
    if rank > 1:
        add(sectors.two_body, rank - 2, rank - 1, sectors.contract(1, x, rank, rho), 1)


def fast_derivative(sectors, x, rank, rho=None):
    """The same as derivative for one operator c(t), a two-body interaction, and SparseSectors, without the tensors of rank + 1.

    With rho = None the terms above the rank are deleted.
    """
    space, d = sectors.space, {}
    charge = space.charge_of(x)
    if rho is not None and np.any(np.abs(rho[space.mode_charge[:, None] != space.mode_charge[None, :]]) > 1e-14):
        charge = None
    for r in range(1, rank + 1):
        pattern = space.pattern(r - 1, r, charge)
        out = np.zeros(len(pattern.indices), complex)
        space.add_commutator(sectors.one_body, r - 1, r, x[r], 1, 1j, pattern, out)
        if r > 1:
            space.add_commutator(sectors.two_body, r - 1, r, x[r], 2, 1j, pattern, out)
            space.add_commutator(sectors.two_body, r - 2, r - 1, x[r - 1], 1, 1j, pattern, out)
        d[r] = pattern.matrix(out)
    if rho is None:
        return d
    pattern = space.pattern(rank - 1, rank, charge)
    out = np.zeros(len(pattern.indices), complex)
    contracted_top(sectors, x[rank], rank, rho, pattern, out)
    kept, z = {}, pattern.matrix(out)
    for k in range(rank, 0, -1):
        kept[k] = z
        if k > 1:
            z = sectors.contract(1, z, k, rho)/(rank + 2 - k)
    for r, z in kept.items():
        d[r] = d[r] + z
        for n in range(1, r):
            z = -sectors.contract(1, z, r - n + 1, rho)/n
            d[r - n] = d[r - n] + z
    return d


def evolve(sectors, modes, groups, rank, field, dt, n_steps, every=1, delta=0.0, after_step=None, states=True, threads=1):
    """Amplitudes of <0| c_{modes[0]}(t) c_{modes[1]}(t) ... at the times k every dt, as an array (time, state).

    groups contains the sizes of the clusters from left to right, and rank is the largest rank R. If a run diverges, the
    remaining amplitudes are NaN.
    An entry of modes can also be a dictionary {mode: amplitude}, which stands for the operator of an orbital. This requires groups of one operator.
    With delta > 0, the coefficients with a magnitude below delta are removed after every step, which requires SparseSectors.
    after_step(i, y) is called with the tensors of all clusters after the step i, and at the start with i = 0.
    With states=False, the state of the nucleons is not computed, and the function returns None. The sectors are then required only up to the rank R (two-body
    interactions and SparseSectors), and the correlator follows from rlm3d/operator_product.py.
    threads is the number of operators that are treated at the same time, for SparseSectors and a two-body interaction.
    """
    if not states and field == "state":
        raise ValueError("the field state requires the state of the nucleons")
    if delta and not sectors.sparse:
        raise ValueError("the cutoff delta requires SparseSectors")
    if any(isinstance(m, dict) for m in modes) and set(groups) != {1}:
        raise ValueError("orbitals require clusters of one operator")
    if field not in FIELDS:
        raise ValueError(f"field has to be one of {FIELDS}")
    if sum(groups) != len(modes):
        raise ValueError("the clusters do not contain all modes")
    before = np.cumsum([0, *groups[:-1]]).tolist()
    ranks = [min(max(rank, g), n + g) for g, n in zip(groups, before)]
    tops = [min(r + sectors.body - 1, n + g) if field != "vacuum" else r for g, n, r in zip(groups, before, ranks)]
    fast = sectors.sparse and sectors.body == 2 and set(groups) == {1}
    needed = max(max(ranks), 2) if fast else max(tops)
    if needed > sectors.n_max:
        raise ValueError(f"the sectors are required up to {needed} nucleons")
    y = [orbital(sectors, modes[n], r) if isinstance(modes[n], dict) else cluster(sectors, modes[n:n + g], r) for g, n, r in zip(groups, before, ranks)]

    def bras(y):
        out = [np.ones(1, complex)]
        for g, n, x in zip(groups, before, y):
            out.append(sectors.multiply(g, out[-1], n, x))
        return out

    def rhs(y):
        psi = bras(y) if field == "state" else None
        out, jobs = [], []
        for j, (g, n, r, top, x) in enumerate(zip(groups, before, ranks, tops, y)):
            rho = None
            if top > r:
                rho = (sectors.density(psi[j], n) if field == "state"
                       else sum(sectors.density(sp.csr_matrix(y[i][groups[i]][0]).toarray().ravel(), groups[i]) for i in range(j)))
            if fast:
                jobs.append((x, r, rho))
            else:
                out.append(derivative(sectors, g, x, r, top, rho))
        if fast:
            sectors.space                   # it is created before the threads start
            for charge in {sectors.space.charge_of(x) for x, _, _ in jobs}:
                for r in range(1, max(ranks) + 1):
                    sectors.space.pattern(r - 1, r, charge)
            with ThreadPoolExecutor(threads) as pool:
                return list(pool.map(lambda job: fast_derivative(sectors, *job), jobs))
        return out

    def add(y, h, d):
        return [{r: a[r] + h*b[r] for r in a} for a, b in zip(y, d)]

    out = np.full((n_steps//every + 1, sectors.dim[len(modes)]), np.nan, complex) if states else None
    if after_step is not None:
        after_step(0, y)
    for i in range(n_steps + 1):
        if states and i % every == 0:
            out[i//every] = bras(y)[-1]
            if not np.isfinite(out[i//every]).all():
                break
        if i == n_steps:
            break
        k1 = rhs(y)
        k2 = rhs(add(y, dt/2, k1))
        k3 = rhs(add(y, dt/2, k2))
        k4 = rhs(add(y, dt, k3))
        for h, k in ((dt/6, k1), (dt/3, k2), (dt/3, k3), (dt/6, k4)):
            y = add(y, h, k)
        if delta:
            y = [remove_small(x, delta) for x in y]
        if after_step is not None:
            after_step(i + 1, y)
    return out


def correlators(psi):
    """<0| O(t) O^dag |0> at the times of psi and at two times these values, from psi(t) = <0| O(t) with psi(0) real.

    For a real Hamiltonian and a real source <0| O(2t) O^dag |0> is the sum of psi_K(t)^2 without a complex conjugation.
    """
    return psi @ psi[0], np.sum(psi**2, axis=1)


def point_source(p, n_nucleons):
    """Terms (coefficient, modes) of a normalized operator O with n_nucleons between 2 and 8 in the orbitals with l = 0.

    Two nucleons are p and n with spin up, three contain also n with spin down, and four all components. They are at one point with the center of mass in the
    0s state. For more than four nucleons, four are at r_n and the others at r_(n+1) with equal coefficients, which is only a test case.
    """
    d, b2 = p.modes_per_radius, HBARC**2/(n_nucleons*p.m_n*p.omega)
    kinds = {2: (0, 1), 3: (0, 1, 3)}.get(n_nucleons, (0, 1, 2, 3))
    out = []
    for n in range(p.n_r - (n_nucleons > 4)):
        modes = [n*d + k for k in kinds] + [(n + 1)*d + k for k in range(n_nucleons - 4)]
        r = p.radius(n + 1)
        out.append((math.exp(-r**2/(2*b2))/r**(n_nucleons - 2) if n_nucleons <= 4 else 1.0, tuple(modes[::-1])))
    norm = math.sqrt(sum(x*x for x, _ in out))
    return [(x/norm, m) for x, m in out]


def exact(sectors, psi0, n_nucleons, times):
    """Exact correlator <0| O(t) O^dag |0> at uniformly spaced times that start at zero, for the real amplitudes psi0 of <0| O."""
    from scipy.sparse.linalg import expm_multiply
    y = expm_multiply(-1j*sectors.h[n_nucleons], psi0.astype(complex), start=0, stop=times[-1], num=len(times), endpoint=True)
    return y @ psi0
