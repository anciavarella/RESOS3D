"""Pair operators c c on the cubic lattice with all components of the spin, a cutoff of the rank, and a mean field, in the sparse form of separate_sparse.py (DD_SCATTERING_PLAN.md).

The operator B = sum x[K, M] c^dag_K c_M contains r - 2 modes in K and r modes in M. With an additional mode z, which is at no site of the lattice, the operator c^dag_z B has r - 1 modes in the first set. Therefore, the kernels of
separate_sparse.py apply to it without a change of the equations, if the interaction is not applied to the site of z. The density has no elements for z, so that z is never contracted. The products of rank R + 1 and, for the three-body
coupling, of rank R + 2 are replaced with the density of the other pair as in separate_sparse.py, or deleted. The rank 2 is c c, and the rank 4 is exact for the second pair of four nucleons.

The step is the Trotter circuit of cubic.py. The interaction with the removal of the products is integrated with the fourth order Runge-Kutta method for the density at the center of the step, so that the error is of second order.

For two deuterons with S = 0 the density of the other pair is averaged over the component of its spin. It is then invariant under rotations of the spin, and the evolution conserves the total spin. Therefore, the operator
sum_m c_m D_m D_(-m) has the same vacuum matrix elements with a state with S = 0 as 3^(1/2) D_(-1) D_1, and only the operators p up n up and p down n down are evolved. The density of D_0 without the average would contain the products of
p up with p down, which vanish in the average.
"""
import itertools

import numpy as np
from numba import njit

from .dd_channels import COMPONENTS, differences
from .dd_product import _sign, _split, _subsets, antisymmetric, relative
from .records import RowBudgetExceeded
from .separate_sparse import SparseOperators, _collect, _derivative, _links_block, _sum, site_table


class SparsePair:
    """One pair operator with the coefficients x[i, m] of c_(m, second) c_(i, first) for the components (first, second) of the proton and the neutron."""

    def __init__(self, p, x, components, dt, rank, delta=0.0, floor=0.01, max_terms=None):
        if rank < 2:
            raise ValueError("the rank has to be at least 2")
        self.p, self.dt, self.rank, self.delta, self.floor, self.max_terms = p, dt, rank, delta, floor*delta, max_terms
        self.n, self.bits = p.n_modes + 4, (p.n_modes + 3).bit_length()
        if (2*rank - 1)*self.bits + 3 > 63:
            raise ValueError("a product does not fit into 63 bits")
        self.z = p.n_modes                                                      # the additional mode
        single = SparseOperators(p, [0], dt, rank=1)
        self.partners = [np.append(q, -1) for q in single.partners]
        self.angle, self.generator = single.angle, site_table(p)
        self.components = components
        i, m = np.nonzero(np.abs(x) > 1e-14)
        a, b = 4*i + components[0], 4*m + components[1]
        # c_M is stored in decreasing order of the modes, and the product is c_b c_a
        sign, low, high = np.where(a < b, 1, -1), np.minimum(a, b), np.maximum(a, b)
        keys = ((2 << self.bits | self.z) << 2*self.bits) | low << self.bits | high
        self.op = keys.astype(np.int64), (sign*x[i, m]).astype(complex)
        self.steps, self.record, self.lost = 0, np.zeros(2), np.zeros(4)

    def _kinetic(self, op, order):
        for q in order:
            op = _links_block(*op, q, np.cos(self.angle), np.sin(self.angle), self.floor, self.bits)
        return op

    def _rhs(self, op, rho):
        table = _derivative(*op, *self.generator, self.rank, rho is not None, self.zero if rho is None else rho, self.floor/self.dt, self.bits, 4, self.lost, self.p.n_sites)
        return _collect(*table, 0.0, np.zeros(2))

    def step(self, rho=None):
        """One step with the density rho[l, o] = <c^dag_l c_o> of the other pair at the center of the step in all modes, or without a field."""
        self.zero = np.zeros((1, 1), complex)
        if rho is not None:
            full = np.zeros((self.n, self.n), complex)
            full[:self.z, :self.z] = rho
            rho = full
        add = lambda a, b, h: _collect(*_sum(*a, *b, h), 0.0, np.zeros(2))
        op, h = self._kinetic(self.op, self.partners), self.dt
        k1 = self._rhs(op, rho)
        k2 = self._rhs(add(op, k1, h/2), rho)
        k3 = self._rhs(add(op, k2, h/2), rho)
        k4 = self._rhs(add(op, k3, h), rho)
        for k, w in ((k1, h/6), (k2, h/3), (k3, h/3), (k4, h/6)):
            op = add(op, k, w)
        op = self._kinetic(op, self.partners[::-1])
        use = np.abs(op[1]) >= self.delta
        self.record += [np.sum(~use), np.sum(np.abs(op[1][~use])**2)]
        self.op = op[0][use], op[1][use]
        self.steps += 1
        if self.max_terms is not None and use.sum() > self.max_terms:
            raise RowBudgetExceeded(int(use.sum()), self.max_terms, self.steps)

    @property
    def phase(self):
        """The energy 6 t of each nucleon, which is not contained in the links."""
        return np.exp(-12j*self.p.hopping*self.dt*self.steps)

    def bra(self):
        """The coefficients x[i, m] of the products c c, which are the amplitudes of <0| B, with the phase."""
        N = self.p.n_sites
        modes, which = _split(self.op[0], self.bits, 2)
        y = self.op[1][which]*self.phase
        out = np.zeros((N, N), complex)
        low, high = modes[:, 1], modes[:, 2]
        for a, b, sign in ((low, high, 1), (high, low, -1)):
            use = (a & 3 == self.components[0]) & (b & 3 == self.components[1])
            out[a[use] >> 2, b[use] >> 2] += sign*y[use]
        return out


@njit(cache=True)
def _outer(out, s1, s2, x, A, D):
    """out[M2 - M1, l1 - M1, l2 - M1] += x A[l1, l2]."""
    N = len(D)
    for e in range(len(x)):
        m = s1[e]
        for l1 in range(N):
            for l2 in range(N):
                out[D[s2[e], m], D[l1, m], D[l2, m]] += x[e]*A[l1, l2]


@njit(cache=True)
def _inner(out, s, x, A, D):
    """out[M2 - M1, M3 - M1, l - M1] += x A[K, l]."""
    N = len(D)
    for e in range(len(x)):
        m = s[1, e]
        u, v = D[s[2, e], m], D[s[3, e], m]
        for l in range(N):
            out[u, v, D[l, m]] += x[e]*A[s[0, e], l]


def pair_product(a, components, B, S, L):
    """The amplitudes of <0| A B with total momentum zero in the normalization of dd_exact.py, for the coefficients a[j, n] of c_(n, components[1]) c_(j, components[0]) in A and a SparsePair B."""
    D, N = differences(L), L**3
    amplitude = {tuple(components): a, tuple(components)[::-1]: -a.T}           # <0| A c^dag_1 c^dag_2 |0> for the components of the nucleons 1 and 2
    parts = {}
    for r in (2, 3):
        modes, which = _split(B.op[0], B.bits, r)
        y = B.op[1][which]*B.phase
        modes = modes[:, [i for i in range(2*r - 1) if i != r - 2]]             # without the additional mode, which has the largest number in K
        spin, site = modes & 3, modes >> 2
        code = spin @ (4**np.arange(spin.shape[1]))
        for c in np.unique(code):
            use = code == c
            comp = tuple(int(q) for q in spin[use][0])
            K, M = comp[:r - 2], comp[r - 2:]
            parts.setdefault((K, tuple(sorted(M))), []).append((M, np.ascontiguousarray(site[use].T), y[use]))
    out = []
    for comp in COMPONENTS[S]:
        total = np.zeros((N,)*3, complex)
        for r in (2, 3):
            for (c1, c2), (s, rest, sign, number) in _subsets(comp, r).items():
                y, used = np.zeros((N,)*3, complex), False
                for (K, M), terms in parts.items():
                    if len(M) != r or M != tuple(sorted(c1)):
                        continue
                    A = amplitude.get(K + c2)
                    if A is None:
                        continue
                    for m, site, x in terms:
                        perms = [q for q in itertools.permutations(range(r)) if tuple(m[i] for i in q) == c1]
                        w = _sign(perms[0])*len(perms)*x
                        if r == 2:
                            _outer(y, site[perms[0][0]], site[perms[0][1]], w, np.ascontiguousarray(A), D)
                        else:                   # c^dag_z is on the right of c^dag_K
                            _inner(y, site[[0] + [1 + i for i in perms[0]]], -w, np.ascontiguousarray(A), D)
                        used = True
                if used:
                    total += number*sign*relative(y, s + rest, D)
        out.append(total)
    y = antisymmetric(np.array(out), S, L)
    return np.array([-v*(0.5 if c[0] == c[1] else 1.0) for c, v in zip(COMPONENTS[S], y)])


def spin_zero(y, L):
    """The part with the total spin 0 of an antisymmetric state with S = 0 in dd_exact.py, whose components have S_z = 0."""
    D = differences(L)
    configurations = [(0, 1, 0, 1), (1, 0, 1, 0), (0, 1, 1, 0), (1, 0, 0, 1), (0, 0, 1, 1), (1, 1, 0, 0)]        # spins of p, p, n, n
    square = np.zeros((6, 6))                           # S^2 = sum_i s_i^2 + 2 sum_(i<j) s_i s_j, and 2 s_i s_j = P_ij - 1/2 for the exchange P_ij of two spins
    for a, c in enumerate(configurations):
        square[a, a] += 4*0.75 - 6*0.5
        for i, j in itertools.combinations(range(4), 2):
            q = list(c)
            q[i], q[j] = q[j], q[i]
            square[configurations.index(tuple(q)), a] += 1
    projector = (square - 2*np.eye(6)) @ (square - 6*np.eye(6))/12
    A, B, C = y[0], 2*y[1], 2*y[2]
    swap = lambda order: relative(A, order, D)
    values = [A, swap((1, 0, 3, 2)), -swap((0, 1, 3, 2)), -swap((1, 0, 2, 3)), B, C]
    row = lambda n: sum(projector[n, m]*v for m, v in enumerate(values))
    return np.array([row(0), row(4)/2, row(5)/2])
