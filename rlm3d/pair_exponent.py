"""Evolution of several pairs with a truncated exponent, which is unitary for every truncation.

The time tau of one segment is evolved with

    U(tau) = U_0(tau/2) exp(-i [K_2(tau) + K_3(tau) + K_4(tau) + ...]) U_0(tau/2),

where U_0 is the exact evolution without interaction and K_k acts on k nucleons. U is a symmetric matrix, so that all K_k are real and symmetric. K_2 is obtained from the exact evolution of a proton and a
neutron, and each further K_k from the logarithm of the evolution of k nucleons after the subtraction of the terms with fewer nucleons. A truncation at k nucleons is exact for up to k nucleons and
does not depend on the number of nucleons to which it is applied. K_2(tau)/tau is an effective interaction, which is equal to the contact interaction for tau = 0. With the contact interaction
in place of it the segment is the symmetric Trotter step.

The error of the symmetric Trotter step of the order tau^3 contains commutators with one or two kinetic terms, which act on at most three nucleons. Therefore, the error of a fixed time is of the
order tau^2 with K_2 and tau^4 with K_2 and K_3.

The eigenvalues of K are phases between -pi and pi. The logarithm is not continuous if a phase reaches pi, and the largest phase is therefore returned with every K.
"""
import numpy as np
import scipy.sparse as sp
from scipy.special import jv

SECTORS = {2: [(1, 1)], 3: [(1, 1), (2, 1), (1, 2)], 4: [(1, 1), (2, 1), (1, 2), (2, 2)]}
DENSE = 450     # largest number of states for which the exponential is computed with a diagonalization


class ExponentialEvolution:
    """Segments for the Hamiltonian of a PairPowers object B.

    kind is "exponent" for K_k with at most order nucleons, or "trotter" for the contact interaction. For order = 4 the terms with three protons and one neutron, or one proton and three
    neutrons, are not included.
    """

    def __init__(self, B, kind="exponent", order=2):
        if kind not in ("exponent", "trotter"):
            raise ValueError("kind has to be exponent or trotter")
        self.B, self.kind, self.sectors = B, kind, SECTORS[2 if kind == "trotter" else order]
        self.free, self.exact, self.maps = {}, {}, {}
        one = np.kron(B.h.toarray(), np.eye(B.D)) + np.kron(np.eye(B.D), B.h.toarray())
        self.v = B.hamiltonian(1, 1)[0].toarray() - one

    def _free(self, k, t):
        """exp(-i H_0 t) of k identical nucleons."""
        if k not in self.free:
            self.free[k] = np.linalg.eigh(self.B.hamiltonian(k, 0)[0].toarray())
        e, u = self.free[k]
        return (u*np.exp(-1j*e*t)) @ u.T

    def _lift_map(self, sector, target):
        """Sparse matrix from the elements of an operator in the space of the sector to its elements in the space of the target, and their positions."""
        if (sector, target) not in self.maps:
            parts = []
            for j, k in zip(sector, target):
                W = self.B.split(j, k).tocoo()
                rest = self.B.split(j, k).shape[0]//len(self.B.subsets[j])
                order = np.argsort(W.row % rest, kind="stable")          # equal numbers of entries for each state of the other nucleons
                parts.append([x[order].reshape(rest, -1) for x in (W.row//rest, W.col, W.data)])
            (a, s, x), (b, t, y) = parts
            n_low, n_high = len(self.B.subsets[sector[1]]), len(self.B.subsets[target[1]])

            def join(p, q, n):
                return (p[:, None, :, None]*n + q[None, :, None, :]).reshape(len(p)*len(q), -1)
            low, high = join(a.astype(np.int64), b, n_low), join(s.astype(np.int64), t, n_high)
            sign = (x[:, None, :, None]*y[None, :, None, :]).reshape(low.shape)
            m = low.shape[1]
            i, j = (z.ravel() for z in np.meshgrid(np.arange(m), np.arange(m), indexing="ij"))
            size, big = len(self.B.subsets[sector[0]])*n_low, len(self.B.subsets[target[0]])*n_high
            element, position = (low[:, i]*size + low[:, j]).ravel(), (high[:, i]*big + high[:, j]).ravel()
            value = (sign[:, i]*sign[:, j]).ravel()
            use = self._pattern(sector).ravel()[element]
            place, index = np.unique(position[use], return_inverse=True)
            self.maps[sector, target] = sp.csr_matrix((value[use], (index, element[use])), (len(place), size**2)), place, big
        return self.maps[sector, target]

    def _pattern(self, sector):
        """The elements of an operator that are allowed by the conserved quantum numbers, from the connected states of the Hamiltonian."""
        H = self.B.hamiltonian(*sector)[0]
        _, label = sp.csgraph.connected_components(abs(H) > 1e-10)
        return label[:, None] == label

    def lift(self, K, sector, target):
        """The operator K of the sector (protons, neutrons) in the space of the target, as a sparse matrix."""
        if sector == target:
            return sp.csr_matrix(K)
        M, place, size = self._lift_map(sector, target)
        return sp.csr_matrix((M @ K.ravel(), (place//size, place % size)), (size, size))

    def generators(self, tau):
        """{sector: K} for the time tau of a segment, and the largest phase."""
        if self.kind == "trotter":
            return {(1, 1): tau*self.v}, np.abs(np.linalg.eigvalsh(tau*self.v)).max()
        out, largest = {}, 0.0
        for q in self.sectors:
            if q not in self.exact:
                self.exact[q] = np.linalg.eigh(self.B.hamiltonian(*q)[0].toarray())
            e, u = self.exact[q]
            half = np.kron(self._free(q[0], -tau/2), self._free(q[1], -tau/2))
            W = half @ ((u*np.exp(-1j*e*tau)) @ u.T) @ half
            _, v = np.linalg.eigh(W.real + 0.7316*W.imag)                 # W is symmetric, so that the real and imaginary parts commute
            D = v.T @ W @ v
            if np.abs(D - np.diag(np.diag(D))).max() > 1e-8:
                raise RuntimeError("the phases are degenerate")
            phase = np.angle(np.diag(D))
            largest = max(largest, np.abs(phase).max())
            K = -(v*phase) @ v.T
            for s, x in out.items():
                if s[0] <= q[0] and s[1] <= q[1]:
                    K = K - self.lift(x, s, q).toarray()
            out[q] = K
        return out, largest

    def evolve(self, x, pairs, tau, segments, record=False):
        """<x| after the given number of segments, where x[protons, neutrons] is a state with equal numbers of protons and neutrons.

        With record=True the states after each segment are returned. The second result is the largest phase.
        """
        K, phase = self.generators(tau)
        A = sum(self.lift(k, q, (pairs, pairs)) for q, k in K.items() if max(q) <= pairs)
        half, whole = self._free(pairs, tau/2), self._free(pairs, tau)
        y, states = half.T @ x @ half, []
        if A.shape[0] <= DENSE:
            e, u = np.linalg.eigh(A.toarray())
            E = (u*np.exp(-1j*e)) @ u.T

            def apply(z):
                return (E @ z.ravel()).reshape(z.shape)
        else:
            radius = np.asarray(abs(A).sum(axis=1)).max()

            def apply(z):
                return self._chebyshev(A, z.ravel(), radius).reshape(z.shape)
        for k in range(segments):
            y = apply(y)
            if record:
                states.append(half.T @ y @ half)
            if k < segments - 1:
                y = whole.T @ y @ whole
        return (states if record else half.T @ y @ half), phase

    @staticmethod
    def _chebyshev(A, x, radius, tol=1e-12):
        """exp(-i A) x for a real symmetric A with eigenvalues between -radius and radius."""
        if radius == 0:
            return x.astype(complex)
        n = np.arange(int(radius + 12*radius**(1/3) + 30))
        b = 2*(-1j)**n*jv(n, radius)
        b[0] /= 2
        old, new = x.astype(complex), A @ x/radius
        out = b[0]*old + b[1]*new
        for k in range(2, np.flatnonzero(np.abs(b) > tol)[-1] + 1):
            old, new = new, 2*(A @ new)/radius - old
            out += b[k]*new
        return out
