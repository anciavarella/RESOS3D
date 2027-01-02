"""Collision of two deuterons from two separately evolved pair operators with a mean field from the other pair.

The equations are those of pair_cubic.py with the rank 2 or 3. In place of D(0) and D(R), the two operators are A = sum M_A[i, m] o_m s_i and B = sum M_B[i, m] o_m s_i with the packets of collision_box.py. The Hamiltonian is real, so that the amplitudes
of <0| A(t) B(t) are those of the state that is evolved from M_A and M_B, and the observables are computed with the same functions as for the exact state. The matrices of the packets are symmetric in the proton and the neutron, which the equations of
pair_cubic.py require. The evolution of a single pair is exact.

With w[i, j, m, n] = sum_k y[k, i, j, m] a[k, n] the state for the coefficients a of A and x, y of B is, apart from the sign,

    Psi = (sum over the exchanges of x[i, m] a[j, n]) - W - W^T,      W[(i j), (m n)] = w[i, j, m, n] - w[i, j, n, m],

where W^T is the part of B with two neutrons and contains the same coefficients. The truncation does not conserve the norm of this state.
"""
import numba as nb
import numpy as np

from .collision_box import _add_products, pair_states
from .pair_cubic import FIELDS, PairField
from .pair_cubic import TwoDeuterons as Pairs


@nb.njit(parallel=True, cache=True)
def _add_antisymmetric(psi, w, i, j, x):
    """psi -= W + W^T for the part w[j, m, n] with the first proton at x."""
    n = len(i)
    for p in nb.prange(n):
        if i[p] == x:
            for q in range(n):
                psi[p, q] -= w[j[p], i[q], j[q]] - w[j[p], j[q], i[q]]
        for q in range(n):
            if i[q] == x:
                psi[p, q] -= w[j[q], i[p], j[p]] - w[j[q], j[p], i[p]]


class PairCollision:
    """The two operators with the matrices A and B, which contain only bound states, for the parameters p of cubic.py and the box of collision_box.py."""

    def __init__(self, p, box, A, B, rank, field, dt, dtype=complex):
        if rank not in (2, 3) or field not in FIELDS:
            raise ValueError(f"the rank has to be 2 or 3, and the field one of {FIELDS}")
        if max(np.abs(M - M.T).max() for M in (A, B)) > 1e-10:
            raise ValueError("the matrices of the packets have to be symmetric")
        self.box, self.rank, self.field, self.dt, self.dtype, self.n = box, rank, field, dt, dtype, 0
        self.E = PairField(Pairs(p), dt, dtype)
        self.energy, _, self.other = pair_states(box)
        self.momentum = [box.fourier @ M @ box.fourier.T for M in (A, B)]
        zero = lambda: np.zeros((box.N,)*4, dtype) if rank == 3 else None
        # [number of the other operator, x, y], where B is the first entry
        self.parts = [[0, B.astype(dtype), zero()]] + ([[1, A.astype(dtype), zero()]] if field == "both" else [])
        self.rho = [self.density(q[0], 0.0) for q in self.parts]

    def single(self, n, t):
        """The exact matrix of the operator A (n = 0) or B (n = 1) without the other pair."""
        k, out = np.arange(self.box.N), np.zeros((self.box.N,)*2, complex)
        for P, E in enumerate(self.energy):
            out[k, self.other[P]] = self.momentum[n][k, self.other[P]]*np.exp(-1j*E*t)
        F = self.box.fourier.conj()
        return F.T @ out @ F

    def density(self, n, t):
        if self.field == "none":
            return None
        x = self.single(n, t)
        return (x @ x.conj().T/np.sum(np.abs(x)**2)).astype(self.dtype)

    def _derivative(self, x, rho):
        """The equation of the rank 2 as in pair_large.py."""
        out, s = np.zeros_like(x), np.arange(len(x))
        out[s, s] = x[s, s]
        if rho is not None:
            n = np.diag(rho).real
            out += n*x + n[:, None]*x.T
            out[s, s] -= 2*np.einsum("io,oi->i", rho, x)
        return -1j*self.E.g*out

    def _step(self, x, rho):
        h, free = self.dt, lambda x: self.E.free(x, None)[0]
        k1, y = free(self._derivative(x, rho[0])), free(x)
        k2 = self._derivative(y + h/2*k1, rho[1])
        k3 = self._derivative(y + h/2*k2, rho[1])
        return free(y + h/6*k1 + h/3*(k2 + k3)) + h/6*self._derivative(free(y + h*k3), rho[2])

    def evolve(self, n):
        for _ in range(n):
            t = self.n*self.dt
            for k, q in enumerate(self.parts):
                d = [self.rho[k], self.density(q[0], t + self.dt/2), self.density(q[0], t + self.dt)]
                if self.rank == 2:
                    q[1] = self._step(q[1], d)
                else:
                    q[1], q[2] = self.E.step(q[1], q[2], d)
                self.rho[k] = d[2]
            self.n += 1

    def state(self, S, dtype=complex):
        """The matrix psi of TwoDeuterons in collision_box.py for the instance S, without the normalization."""
        a = (self.parts[1][1] if self.field == "both" else self.single(0, self.n*self.dt)).astype(dtype)
        x, y = self.parts[0][1:]
        psi = S.zeros(dtype)
        _add_products(psi, S.i, S.j, x.astype(dtype), a, 1.0)
        if y is not None:
            for i in range(self.box.N):
                w = np.tensordot(y[:, i], a, axes=(0, 0)).astype(dtype)          # [j, m, n]
                _add_antisymmetric(psi, w, S.i, S.j, i)
        return psi
