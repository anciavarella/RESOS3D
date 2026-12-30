"""Correlators of truncated expansions of the evolved probe with the time divided between the two operators, and with a one-body evolution removed (rlm3d/operator_growth.py).

Division of the time. For an eigenstate |Psi> of H,

    C(t) = <Psi|Theta(t) Theta^dag|Psi> = <Psi|Theta(t/2) Theta^dag(-t/2)|Psi>.

H is real in the basis of the occupation states, and Theta is diagonal. Therefore, <a|Theta^dag(-t/2)|b> = <a|Theta(t/2)|b>^*, and one operator at the time t/2 gives both factors. Both are replaced by the same truncated expansion, and the
intermediate state |Psi> is removed.

Frame. With a one-body Hamiltonian H_1 = sum_{s,k,k'} h_1[k, k'] c^dag_ks c_k's, the operator Theta'(t) = exp(-i H_1 t) Theta(t) exp(i H_1 t) is expanded in place of Theta(t). The evolution with H_1 is the rotation of the operators c_ks with exp(-i h_1 t),
which is applied exactly. It does not change the weights of the ranks for a filling f that is the same at all sites, and it changes the number of strings and the operator entanglement between sites. The frames are

    none      h_1 = 0
    hopping   h_1 = h, for which Theta'(t) = Theta without the interaction
    field     h_1 = h and the mean field of rho_f, i.e. f sum_y (C - delta_xy) V[x, y] at the site x.
"""
from itertools import combinations_with_replacement, permutations

import numpy as np
from scipy.linalg import expm

from .operator_growth import _hop

FRAMES = ("none", "hopping", "field")


def frame_hamiltonian(X, frame, f):
    """h_1 for the OperatorGrowth X, whose V contains the factor of the interaction, or None."""
    if frame == "none":
        return None
    if frame == "hopping":
        return X.box.h
    return X.box.h + np.diag(f*(X.C*X.V.sum(axis=1) - np.diag(X.V)))


def rotation(X, h, t):
    """The unitary matrix that takes the elements of an operator of one component to those of exp(-i H_1 t) O exp(i H_1 t)."""
    S, N = X.S, X.N
    W = np.zeros((S.D, S.D), complex)
    for sets, block in zip(S.sets, S.block):
        index, T = {s: i for i, s in enumerate(sets)}, np.zeros((len(sets),)*2)
        for j, b in enumerate(sets):
            for m in range(N):
                for k in range(N):
                    if b >> m & 1 and h[k, m] != 0 and (k == m or not b >> k & 1):
                        a, sign = _hop(b, (k,), (m,))
                        T[index[a], j] += sign*h[k, m]
        P = expm(-1j*T*t)
        W[np.ix_(block.ravel(), block.ravel())] = np.kron(P, P.conj())
    return W


class Truncation:
    """The truncated expansions of the coefficients c with their size largest strings (strings) or terms at the cut of the sites sites (bond)."""

    def __init__(self, X, c, sites):
        self.X, self.c = X, c
        self.sorted = np.sort(np.abs(c).ravel())[::-1]
        cut, self.pieces, C = X.S.cut(sites), [], X.C
        for d in combinations_with_replacement(sorted(cut), C):
            index = [cut[x][0] for x in d]
            sign = 1.0
            for j, x in enumerate(d):
                sign = sign*cut[x][1].reshape([-1 if i == j else 1 for i in range(C)])
            shape = [k for i in index for k in i.shape]
            order = [2*i for i in range(C)] + [2*i + 1 for i in range(C)]
            Y = (c[np.ix_(*(i.ravel() for i in index))]*sign).reshape(shape).transpose(order)
            u, s, w = np.linalg.svd(Y.reshape(int(np.prod(Y.shape[:C])), -1), full_matrices=False)
            self.pieces.append((d, index, sign, Y.shape, np.argsort(order), u, s, w))
        self.schmidt = np.sort(np.concatenate([np.repeat(p[6], len(set(permutations(p[0])))) for p in self.pieces]))[::-1]

    def keep(self, kind, size):
        """The truncated coefficients, or None if size is larger than the number of all terms. Terms that are equal to the last one are kept."""
        C, values = self.X.C, self.sorted if kind == "strings" else self.schmidt
        if size > len(values):
            return None
        least = values[size - 1]*(1 - 1e-10)
        if kind == "strings":
            return np.where(np.abs(self.c) >= least, self.c, 0)
        out = np.zeros_like(self.c)
        for d, index, sign, shape, back, u, s, w in self.pieces:
            k = int(np.sum(s >= least))
            if k == 0:
                continue
            Y = ((u[:, :k]*s[:k]) @ w[:k]).reshape(shape).transpose(back).reshape([i.size for i in index])*sign
            for p in {tuple(d[i] for i in q): q for q in permutations(range(C))}.values():
                out[np.ix_(*(index[i].ravel() for i in p))] = Y.transpose(p)
        return out


class SplitCorrelator:
    """The correlators for the state psi of A nucleons, or for the ground state if psi is None, for the filling f of the strings."""

    def __init__(self, X, A, f, psi=None):
        self.X, self.f, C, S = X, f, X.C, X.S
        self.n = A//C
        E, U, number = X.solve((self.n,)*C)
        self.psi, self.energies = U[:, 0] if psi is None else psi, E - E[0]
        chi = number @ X.theta.conj()*self.psi
        self.chi = chi - (self.psi @ chi)*self.psi
        self.weights = np.abs(U.T @ self.chi)**2
        self.block, self.shape = S.block[self.n].ravel(), (len(S.sets[self.n]),)*C
        self.M = S.matrix(f).toarray()
        self.forward = self.M*S.weights(f)

    def coefficients(self, t, h=None):
        """The coefficients of Theta'(t) without the part proportional to 1, and the matrix from the coefficients to the elements of Theta(t) between states of A nucleons."""
        X = self.X
        W = np.eye(X.S.D) if h is None else rotation(X, h, t)
        c = X.transform(X.elements(t), self.forward @ W)
        c[(0,)*X.C] = 0
        return c, (W.conj().T @ self.M.T)[self.block]

    def matrix(self, c, back):
        """<a|O|b> for the states of A nucleons."""
        C, k = self.X.C, len(self.X.S.sets[self.n])
        for _ in range(C):
            c = np.moveaxis((back @ c.reshape(c.shape[0], -1)).reshape((len(back),) + c.shape[1:]), 0, -1)
        return c.reshape((k, k)*C).transpose([2*i for i in range(C)] + [2*i + 1 for i in range(C)]).reshape(k**C, -1)

    def direct(self, O):
        """<Psi|O (Theta^dag - <Theta^dag>)|Psi>."""
        return self.psi @ O @ self.chi

    def split(self, O):
        """<Psi|O (1 - |Psi><Psi|) O^*|Psi> with the complex conjugate O^* of the elements."""
        left, right = self.psi @ O, O.conj() @ self.psi
        return left @ right - (left @ self.psi)*(self.psi @ right)
