"""Evolution of the probe with the positions of the other nucleons fixed (Part 2 of CLOSURE_PLAN.md).

The interaction is diagonal in the sites. For fixed positions of the other nucleons the nucleon i has the Hamiltonian h_i = T_i + sum_(j != i) V(x_i, x_j), and the operator Theta = sum_i theta_i is approximated by

    order 1    Theta_1(t) = sum_i exp(i h_i t) theta_i exp(-i h_i t),
    order 2    Theta_2(t) = sum_(i < j) exp(i h_ij t) (theta_i + theta_j) exp(-i h_ij t) - (A - 2) Theta_1(t),

where h_ij contains the hopping of two nucleons, their interaction, and the potential of the others. The order 1 is exact for one nucleon and the order 2 for two nucleons. The hopping of the other nucleons during the evolution is omitted.
Both operators are symmetric sums over the nucleons, so that the antisymmetry of the state is preserved. The correlator is <Psi| Theta_n(t) |chi> with |chi> = (Theta^dag - <Theta^dag>) |Psi>.

The state is that of ExactNucleus. For a nucleon of one component the vectors c_x |Psi> and c_x |chi> are formed for each configuration of the others. h_i depends only on the numbers of the other nucleons at the sites, so that the
configurations with equal numbers are summed first. No sampling is required.
"""
from itertools import combinations

import numpy as np


def _groups(key):
    """The order that sorts key, the start of each group of equal values, and these values."""
    order = np.argsort(key, kind="stable")
    values, start = np.unique(key[order], return_index=True)
    return order, np.append(start, len(key)), values


class SpectatorProbe:
    def __init__(self, X, psi, chi):
        """X is the ExactNucleus, psi the real state at the left, and chi the state at the right."""
        self.X, self.psi, self.chi = X, psi, chi.astype(complex)
        self.N, self.h, self.V = X.box.N, X.box.h, X.box.V
        self.base = 5**np.arange(self.N)                        # a site contains at most four nucleons, so that sum n_x 5^x is a unique label of the numbers n_x
        self._tuples = {r: list(combinations(range(self.N), r)) for r in (1, 2)}
        self.key = (X.occupied @ self.base).astype(np.int64)

    def _collect(self, parts):
        """The matrices R[x, y] = sum conj(f_x) g_y for each set of numbers, from the parts (label of the fixed components, f, g, groups of the other components)."""
        out = {}
        for label, f, g, (order, start, values) in parts:
            f, g = f[:, order], g[:, order]
            for v, a, b in zip(values, start[:-1], start[1:]):
                R = f[:, a:b] @ g[:, a:b].T
                k = int(label + v)
                out[k] = out[k] + R if k in out else R
        return out

    def _single(self):
        """The matrices for one nucleon."""
        X, D = self.X, self.X.D
        _, sets = X._removals(1)
        others = _groups((self.key[:, None, None] + self.key[None, :, None] + self.key[None, None, :]).ravel())
        left, right = self.psi.reshape(D, -1), self.chi.reshape(D, -1)
        parts = ((self._label(index, sign, 1), sign[:, None]*left[index], sign[:, None]*right[index], others) for index, sign in sets)
        return self._collect(parts)

    def _label(self, index, sign, r):
        """The label of the other nucleons of the component from which r nucleons were removed."""
        if self.X.n == r:
            return 0
        q = np.flatnonzero(sign)[0]
        sites = np.array(self._tuples[r][q])
        return int(self.key[index[q]] - self.base[sites].sum())

    def _pair(self):
        """The matrices for two nucleons, summed over all pairs of the state."""
        X, N, D = self.X, self.N, self.X.D
        _, one = X._removals(1)
        others = _groups((self.key[:, None] + self.key[None, :]).ravel())
        left, right = self.psi.reshape(D, D, -1), self.chi.reshape(D, D, -1)

        def distinct():
            for i, s in one:
                for j, u in one:
                    sign = (s[:, None]*u[None, :]).reshape(N*N, 1)
                    pick = lambda v: sign*v[i[:, None], j[None, :]].reshape(N*N, -1)
                    yield self._label(i, s, 1) + self._label(j, u, 1), pick(left), pick(right), others
        out = {k: 6*R for k, R in self._collect(distinct()).items()}                              # six pairs of components
        if X.n > 1:
            tuples, two = X._removals(2)
            x, y = tuples.T
            rest = _groups((self.key[:, None, None] + self.key[None, :, None] + self.key[None, None, :]).ravel())

            def equal():
                for index, sign in two:
                    def pick(v):
                        w = np.zeros((N, N, D**3), v.dtype)
                        w[x, y] = sign[:, None]*v.reshape(D, -1)[index]
                        w[y, x] = -w[x, y]
                        return w.reshape(N*N, -1)
                    yield self._label(index, sign, 2), pick(self.psi), pick(self.chi), rest
            for k, R in self._collect(equal()).items():                                           # four components, and each pair is counted twice
                out[k] = out.get(k, 0) + 2*R
        return out

    def _trace(self, matrices, free, theta, t, chunk=256):
        """sum over the sets of numbers of sum_xy (exp(i h t) theta exp(-i h t))_xy R_xy, where h is free and the potential of the other nucleons, and theta is diagonal."""
        keys, out = np.array(list(matrices)), np.zeros(len(t), complex)
        chunk = max(1, chunk*8//len(free))
        for lo in range(0, len(keys), chunk):
            k = keys[lo:lo + chunk]
            numbers = (k[:, None]//self.base[None, :]) % 5
            U = numbers @ self.V
            if len(free) == self.N**2:
                U = (U[:, :, None] + U[:, None, :]).reshape(len(k), -1)
            e, u = np.linalg.eigh(free + np.eye(len(free))*U[:, None, :])
            R = np.array([matrices[q] for q in k])
            v = u.transpose(0, 2, 1)
            B = (v @ (theta[None, :, None]*u))*(v @ R @ u)
            E = np.exp(-1j*t[None, :, None]*e[:, None, :])
            out += np.sum((E.conj() @ B)*E, axis=(0, 2))
        return out

    def correlator(self, theta, t, order=1):
        """C(t) for the diagonal elements theta of the one-body operator."""
        N, A, one = self.N, 4*self.X.n, np.eye(self.N)
        single = 4*self._trace(self._single(), self.h, theta, t)
        if order == 1:
            return single
        free = np.kron(self.h, one) + np.kron(one, self.h) + np.diag(self.V.ravel())
        pair = self._trace(self._pair(), free, (theta[:, None] + theta[None, :]).ravel(), t)
        return pair - (A - 2)*single
