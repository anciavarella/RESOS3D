"""Exact ground state and density response of A = 4 n nucleons in a small open box, for tests of the evolution of the probe with the number of nucleons.

Every one of the four components contains n nucleons on N sites, and the interaction does not depend on the component. The state is an array psi[a, b, c, d] with the D = N!/(n! (N - n)!) sets of occupied sites of each component. The
hopping acts on one index, and the interaction is diagonal. Boxes with N = 8 (up to A = 16) and N = 12 (up to A = 8) can be used. The box has walls, so that the density is not uniform and no projection on the total momentum is required.
"""
from itertools import combinations, product

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh

from .basis import HBARC, M_N
from .probe_cubic import COMPONENTS, Expectation


class OpenBox:
    """The sites of a box with walls, the one-body Hamiltonian h, and the interaction V for g_0 at one site and g_1 for neighbors, in MeV."""

    def __init__(self, shape, a, g):
        self.x = np.array(list(product(*map(range, shape))))
        self.a, self.N = a, len(self.x)
        d = np.abs(self.x[:, None] - self.x[None]).sum(axis=-1)
        t = HBARC**2/(2*M_N*a**2)
        self.h = 6*t*(d == 0) - t*(d == 1)
        self.V = g[0]*(d == 0) + g[1]*(d == 1)

    def probe(self, q):
        """The matrices Theta_q, Theta_q^dag, and J = [H, Theta_q^dag] for a momentum q in fm^-1."""
        e = np.exp(1j*self.a*(self.x @ np.array(q)))
        return np.diag(e.conj()), np.diag(e), self.h*(e[None, :] - e[:, None])


class ExactNucleus:
    def __init__(self, box, n):
        self.box, self.n, N = box, n, box.N
        self.sets = list(combinations(range(N), n))
        self.index = {s: i for i, s in enumerate(self.sets)}
        self.D = D = len(self.sets)
        self.occupied = np.zeros((D, N))
        for i, s in enumerate(self.sets):
            self.occupied[i, list(s)] = 1
        # hop[k, k'] is <a| c^dag_k c_k' |b>, stored as the lists of its elements
        elements = {}
        for j, s in enumerate(self.sets):
            for r, m in enumerate(s):
                rest = s[:r] + s[r + 1:]
                for k in range(N):
                    if k not in rest:
                        new = tuple(sorted(rest + (k,)))
                        elements.setdefault((k, m), []).append((self.index[new], j, (-1)**(r + new.index(k))))
        self.elements = {key: tuple(np.array(v) for v in zip(*x)) for key, x in elements.items()}
        self.T = self.one_body(box.h).real
        self.potential = self._pairs(box.V)

    def _pairs(self, F):
        """The sum of F[x, y] over all pairs of nucleons for every element of the state."""
        same = ((self.occupied @ F)*self.occupied).sum(axis=1)/2 - np.sum(np.diag(F)*self.occupied, axis=1)/2
        pair = self.occupied @ F @ self.occupied.T
        shape = lambda x, *i: x.reshape([self.D if q in i else 1 for q in range(4)])
        return sum(shape(same, i) for i in range(4)) + sum(shape(pair, i, j) for i in range(4) for j in range(i + 1, 4))

    def correlated_state(self, phi):
        """The determinant of the orbitals phi[x, i] of every component multiplied by prod_{i < j} F(|x_i - x_j|), with the function F that has the lowest energy.

        Returns the energy in MeV, the normalized state, the squares of the distances in units of a^2, and ln F, which is 0 for the largest distance. The energy is an upper bound.
        """
        d = ((self.box.x[:, None] - self.box.x[None])**2).sum(axis=-1)
        kinds = np.unique(d)
        counts = [self._pairs(1.0*(d == k)) for k in kinds[:-1]]                # the number of all pairs is fixed
        u = np.array([np.linalg.det(phi[list(s)]) for s in self.sets])
        base = np.einsum("a,b,c,d->abcd", u, u, u, u)

        def state(x):
            power = sum(y*c for y, c in zip(x, counts))
            psi = base*np.exp(power - power.max())
            return psi/np.sqrt(np.sum(psi**2))

        def energy(x):
            psi = state(x)
            H = self.apply(psi)
            E = np.sum(psi*H)
            return E, np.array([2*np.sum(c*psi*(H - E*psi)) for c in counts])

        fit = minimize(energy, np.zeros(len(counts)), jac=True, method="BFGS", options=dict(gtol=1e-3, maxiter=40))
        return float(fit.fun), state(fit.x), kinds, np.append(fit.x, 0.0)

    def one_body(self, A):
        """The matrix of sum A[k, k'] c^dag_k c_k' for one component."""
        out = np.zeros((self.D, self.D), complex)
        for (k, m), (i, j, s) in self.elements.items():
            out[i, j] += A[k, m]*s
        return out

    def act(self, M, psi):
        """The sum over the components of the matrix M of one component."""
        D, M = self.D, M.astype(np.result_type(M, psi))
        out = (M @ psi.reshape(D, -1)).reshape(psi.shape)
        for i in range(1, 3):
            out += np.matmul(M, psi.reshape(D**i, D, -1)).reshape(psi.shape)
        out += (psi.reshape(-1, D) @ M.T).reshape(psi.shape)
        return out

    def apply(self, psi):
        return self.act(self.T, psi) + self.potential*psi

    def ground_state(self):
        shape = (self.D,)*4
        H = LinearOperator((self.D**4,)*2, matvec=lambda x: self.apply(x.reshape(shape)).ravel(), dtype=float)
        start = np.exp(-(self.potential - self.potential.min())/40)
        T = np.linalg.eigh(self.T)[1][:, 0]
        start = start*np.einsum("a,b,c,d->abcd", T, T, T, T)
        e, v = eigsh(H, k=1, which="SA", v0=start.ravel(), tol=1e-9, ncv=20)
        return float(e[0]), v[:, 0].reshape(shape)

    def response(self, chi, steps=120):
        """Energies and strengths of the state chi."""
        norm = np.vdot(chi, chi).real
        v, old, alpha, beta = chi/np.sqrt(norm), None, [], []
        for _ in range(steps):
            w = self.apply(v)
            alpha.append(np.vdot(v, w).real)
            w = w - alpha[-1]*v - (beta[-1]*old if old is not None else 0)
            beta.append(np.sqrt(np.vdot(w, w).real))
            if beta[-1] < 1e-9:
                break
            old, v = v, w/beta[-1]
        e, u = eigh_tridiagonal(alpha, beta[:-1])
        return e, norm*u[0]**2

    def density(self, psi):
        """rho[k, k'] = <c^dag_k c_k'> of one component."""
        x = psi.reshape(self.D, -1)
        R = x.conj() @ x.T
        return self._contract(R)

    def _contract(self, R):
        out = np.zeros((self.box.N,)*2, R.dtype)
        for (k, m), (i, j, s) in self.elements.items():
            out[k, m] = np.sum(s*R[i, j])
        return out

    def expectation(self, left, chi):
        """The Expectation of probe_cubic.py for the state left at the left and chi = X |right> at the right."""
        D, N = self.D, self.box.N
        R = left.conj().reshape(D, -1) @ chi.reshape(D, -1).T
        one = COMPONENTS*self._contract(R)
        pair = (left.conj().reshape(D*D, -1) @ chi.reshape(D*D, -1).T).reshape(D, D, D, D)         # [a, b, a', b'] for two components
        two = np.zeros((N,)*4, complex)
        half = np.zeros((N, N, D, D), complex)
        for (k, m), (i, j, s) in self.elements.items():
            half[k, m] = np.einsum("q,qbc->bc", s, pair[i, :, j, :])
        for (l, o), (i, j, s) in self.elements.items():
            two[:, l, :, o] = np.einsum("q,kmq->km", s, half[:, :, i, j])
        two *= COMPONENTS*(COMPONENTS - 1)
        if self.n > 1:          # two nucleons of one component, c^dag_k c^dag_l c_l' c_k' = c^dag_k c_k' c^dag_l c_l' - delta(k', l) c^dag_k c_l'
            matrices = {key: self._matrix(key) for key in self.elements}
            for (l, o), B in matrices.items():
                x = R @ B.T                 # sum_b R[a, b] B[c, b]
                for (k, m), (i, j, s) in self.elements.items():
                    two[k, l, m, o] += COMPONENTS*np.sum(s*x[i, j])
            for k in range(N):
                for l in range(N):
                    for o in range(N):
                        two[k, l, l, o] -= one[k, o]
        return Expectation(one, two)

    def _matrix(self, key):
        i, j, s = self.elements[key]
        out = np.zeros((self.D, self.D))
        out[i, j] = s
        return out
