"""Two truncations of the evolved operator that contain the repeated scattering of pairs, for tests at l_max >= 1.

Projection (evolve_projected). Every operator c_a(t) is cut at the rank R as in separate_field.py. Its time derivative is determined by the
condition that the bra <psi_j| = <0| c_1(t) ... c_j(t) has the smallest deviation from the exact derivative -i <psi_j| H. The derivative of the
preceding operators is included, so that c_j also corrects their errors. If the preceding nucleons are in a determinant, the terms that are removed
in the ordering relative to its density are orthogonal to all terms with r <= R. The projection is then equal to the mean field of separate_field.py, and it differs from it
only by the correlations of the preceding nucleons. The projection requires the state of the nucleons and gives the best result of the
separately evolved operators at the rank R. It is not a method for large systems.

Common exponent (evolve_exponent). For a source with one product of operators, O(t) = O exp(S(t)), where S is a sum of terms with r operators c^dag and r operators c for
r = 0, ..., R that move r nucleons from the modes of O to other modes. The terms of S commute, and the derivative follows from the matrix elements of
exp(S) H exp(-S) between O and the states with up to R moved nucleons. These are the equations of the coupled cluster method with the source as a fixed reference. For R = 2, S contains about A^2 N^2/4
coefficients, and the correlator <0| O(t) O^dag |0> is exp(S_0) without the state of A nucleons. This module evaluates the equations with vectors in the sector
of the source, which limits it to small bases.

All functions return the amplitudes of the bra in the form of separate_field.evolve.
"""
from itertools import combinations

import numpy as np
import scipy.sparse as sp

from .prop_numba import quantum_number_codes
from .separate_field import cluster, derivative


def one_radius_source(p, n_nucleons):
    """Terms of a normalized source for one radius and 5 to 8 nucleons: four in the orbital l = 0 and the others in l = 1, m = 0."""
    if p.n_r != 1 or p.l_max < 1 or not 5 <= n_nucleons <= 8:
        raise ValueError("this source is defined for one radius, l_max >= 1, and 5 to 8 nucleons")
    return [(1.0, tuple([*range(4), *range(8, 4 + n_nucleons)][::-1]))]


class Charges:
    """The conserved quantum numbers of the sets of modes, and the linear map from an operator to its action on a bra."""

    def __init__(self, sectors, p):
        self.s, self.mode = sectors, quantum_number_codes(p)
        self.sets = [np.array([sum(self.mode[j] for j in x) for x in y]) for y in sectors.sets]
        self._entries = {}

    def entries(self, n, r, of_operator, total):
        """The nonzero elements of <psi| c^dag_K c_M for r modes in M and r - 1 in K, with the given quantum numbers.

        The result contains the state of n nucleons, the state of n + 1 nucleons, the sign, the number of the coefficient, and the list K dim + M.
        """
        key = n, r, of_operator, total
        if key not in self._entries:
            a, b = self.s.split(n, r - 1), self.s.split(n + 1, r)
            a, b = a[:, self.sets[n][a[2]] == total - of_operator], b[:, self.sets[n + 1][b[2]] == total]
            a = a[:, np.argsort(a[0], kind="stable")]
            low, high = (np.searchsorted(a[0], b[0], side) for side in ("left", "right"))
            count = high - low
            j = np.repeat(np.arange(b.shape[1]), count)
            i = np.arange(count.sum()) + np.repeat(low - np.cumsum(count) + count, count)
            kept, number = np.unique(a[1][i]*self.s.dim[r] + b[1][j], return_inverse=True)
            self._entries[key] = a[2][i], b[2][j], a[3][i]*b[3][j], number, kept
        return self._entries[key]

    def project(self, psi, n, rank, target, of_operator, total, cut):
        """The operator y with the ranks 1, ..., rank for which |<psi| y - target| is smallest, and the relative size of the rest.

        Combinations with a norm of their action below cut**0.5 times the largest one are suppressed, since they are not determined by psi.
        """
        rows = np.flatnonzero(self.sets[n + 1] == total)
        position = np.zeros(self.s.dim[n + 1], int)
        position[rows] = np.arange(len(rows))
        blocks, kept = [], []
        for r in range(1, rank + 1):
            i, j, sign, number, k = self.entries(n, r, of_operator, total)
            m = np.zeros((len(rows), len(k)), complex)
            np.add.at(m, (position[j], number), psi[i]*sign)
            blocks.append(m)
            kept.append(k)
        m, b = np.hstack(blocks), target[rows]
        e, u = np.linalg.eigh(m.conj().T @ m)
        y = u @ (e/(e**2 + (cut*e[-1])**2)*(u.conj().T @ (m.conj().T @ b)))
        rest = np.linalg.norm(m @ y - b)/max(np.linalg.norm(b), 1e-300)
        out = {}
        for r, k, z in zip(range(1, rank + 1), kept, np.split(y, np.cumsum([len(k) for k in kept])[:-1])):
            out[r] = np.zeros(self.s.dim[r - 1]*self.s.dim[r], complex)
            out[r][k] = z
            out[r] = out[r].reshape(self.s.dim[r - 1], self.s.dim[r])
        return out, rest


def runge_kutta(rhs, y, dt):
    k1 = rhs(y)
    k2 = rhs(y + dt/2*k1)
    k3 = rhs(y + dt/2*k2)
    return y + dt/6*(k1 + 2*k2 + 2*k3 + rhs(y + dt*k3))


def evolve_projected(sectors, charges, modes, rank, dt, n_steps, every=1, cut=1e-5):
    """Amplitudes of <0| c_{modes[0]}(t) c_{modes[1]}(t) ... at the times k every dt, with the projection at the rank R = rank."""
    ranks = [min(rank, j + 1) for j in range(len(modes))]
    y = [cluster(sectors, (m,), r) for m, r in zip(modes, ranks)]
    shapes = [(j, r, v.shape) for j, x in enumerate(y) for r, v in x.items()]
    ends = np.cumsum([v.size for x in y for v in x.values()])[:-1]
    code = [int(charges.mode[m]) for m in modes]

    def unpack(z):
        out = [{} for _ in modes]
        for (j, r, shape), v in zip(shapes, np.split(z, ends)):
            out[j][r] = v.reshape(shape)
        return out

    def pack(y):
        return np.concatenate([v.ravel() for x in y for v in x.values()])

    def bras(y):
        out = [np.ones(1, complex)]
        for j, x in enumerate(y):
            out.append(sectors.multiply(1, out[-1], j, x))
        return out

    def rhs(z):
        y, out = unpack(z), []
        psi, change = bras(y), np.zeros(1, complex)
        for j, (x, r) in enumerate(zip(y, ranks)):
            d = derivative(sectors, 1, x, r, r, None)
            if r < j + 1:
                target = -1j*(sectors.h[j + 1].T @ psi[j + 1]) - sectors.multiply(1, change, j, x) - sectors.multiply(1, psi[j], j, d)
                more, _ = charges.project(psi[j], j, r, target, code[j], sum(code[:j + 1]), cut)
                d = {k: d[k] + more[k] for k in d}
            change = sectors.multiply(1, change, j, x) + sectors.multiply(1, psi[j], j, d)
            out.append(d)
        return pack(out)

    return _run(rhs, pack(y), lambda z: bras(unpack(z))[-1], dt, n_steps, every)


class Exponent:
    """The operators that move up to rank nucleons from the modes of the source, in the sector of the source."""

    def __init__(self, sectors, charges, modes, rank):
        A, source = len(modes), tuple(sorted(modes))
        code = charges.mode
        self.rows = np.flatnonzero(charges.sets[A] == sum(code[m] for m in modes))
        self.dim, self.A = sectors.dim[A], A
        self.sign = round(np.linalg.det(np.eye(A)[[source.index(m) for m in modes[::-1]]]))     # c_a c_b |M> with M = (b, a)
        self.h = sectors.h[A][self.rows][:, self.rows].T.tocsr()
        states = {sectors.sets[A][i]: k for k, i in enumerate(self.rows)}
        self.start = states[source]
        empty = [m for m in range(sectors.n_modes) if m not in source]
        entries, self.end = [], []
        for r in range(1, rank + 1):
            for old in combinations(source, r):
                for new in combinations(empty, r):
                    if sum(code[m] for m in old) != sum(code[m] for m in new):
                        continue
                    for x, j in states.items():
                        if any(m not in x for m in old) or any(m in x for m in new):
                            continue
                        y = sorted([m for m in x if m not in old] + list(new))
                        sign = (-1)**(sum(x.index(m) for m in old) + sum(y.index(m) for m in new))
                        entries.append((len(self.end), states[tuple(y)], j, sign))
                        if j == self.start:
                            end = entries[-1][1], sign
                    self.end.append(end)
        self.number, self.i, self.j, self.v = np.array(entries).T
        self.end = np.array(self.end).T
        self.n = self.end.shape[1]

    def exponential(self, s, x):
        m = sp.csr_matrix((s[self.number]*self.v, (self.i, self.j)), shape=(len(self.rows),)*2)
        out = x
        for k in range(1, self.A + 1):
            x = m @ x/k
            out = out + x
        return out

    def rhs(self, y):
        x = np.zeros(len(self.rows), complex)
        x[self.start] = 1
        x = self.exponential(-y[1:], self.h @ self.exponential(y[1:], x))
        return -1j*np.concatenate([[x[self.start]], x[self.end[0]]*self.end[1]])

    def bra(self, y):
        x = np.zeros(len(self.rows), complex)
        x[self.start] = 1
        out = np.zeros(self.dim, complex)
        with np.errstate(over="ignore", invalid="ignore"):
            out[self.rows] = self.sign*np.exp(y[0])*self.exponential(y[1:], x)
        return out


def evolve_exponent(sectors, charges, modes, rank, dt, n_steps, every=1):
    """Amplitudes of <0| c_{modes[0]} c_{modes[1]} ... exp(S(t)) at the times k every dt, with S up to the rank R = rank."""
    e = Exponent(sectors, charges, modes, rank)
    return _run(e.rhs, np.zeros(e.n + 1, complex), e.bra, dt, n_steps, every)


def _run(rhs, y, bra, dt, n_steps, every):
    """The amplitudes at the stored times. They are NaN after the coefficients diverge."""
    first = bra(y)
    out = np.full((n_steps//every + 1, len(first)), np.nan, complex)
    out[0] = first
    for i in range(1, n_steps + 1):
        y = runge_kutta(rhs, y, dt)
        if not np.isfinite(y).all() or np.abs(y).max() > 1e6:
            break
        if i % every == 0:
            out[i//every] = bra(y)
    return out
