"""The hopping of the indices k and k' before the symmetrization, which adds that of l and l' (scratch)."""
import numpy as np
from numba import njit, prange
from fast import Fast, neighbors, pass1, symmetrize, theta_pass

@njit(parallel=True, fastmath=True, cache=True)
def kinetic_half(Y, D, hb, hv):
    N = Y.shape[0]; z = hb.shape[1]
    for l in prange(N):
        for k in range(N):
            M = Y[k, l]; Dk = D[k, l]
            for j in range(z):
                x = hv[k, j]
                if x != 0:
                    Ya = Y[hb[k, j], l]
                    for q in range(N):
                        for p in range(N):
                            Dk[q, p] += 1j*x*Ya[q, p]
            for q in range(N):
                for j in range(z):
                    x = hv[q, j]
                    if x != 0:
                        a = hb[q, j]
                        for p in range(N):
                            Dk[q, p] -= 1j*x*M[a, p]

class Direct2(Fast):
    def __init__(self, h, V, rho, dtype=np.complex128):
        super().__init__(V, rho, dtype)
        self.h = np.ascontiguousarray(h, float); self.hb, self.hv = neighbors(self.h)
        self.c = self.h @ self.r - self.r @ self.h
    def o2(self, Y, m):
        return 4*np.einsum("kalb,ab->kl", Y, m, optimize=True) - np.einsum("kaol,ao->kl", Y, m, optimize=True)
    def total(self, theta, Y, D):
        V, N, h = self.V, self.N, self.h
        l1, r1, l2, r2 = self.small
        pass1(Y, D, self.r, V, self.n, self.nb, self.vnb, theta, self.rj, self.rr, l1, r1, l2, r2)
        X = 4j*(np.tensordot(V, l1 - r1, axes=(0, 0)) + l1.sum(axis=0)[None]*(V[:, :, None] - V[:, None, :]))
        X -= 1j*(np.tensordot(V, l2 - r2, axes=(0, 0)) + l2.sum(axis=0)[None]*(V[:, :, None] - V[:, None, :]))
        s = np.arange(N)
        D[:, s, :, s] += X.astype(self.dtype)
        kinetic_half(Y, D, self.hb, self.hv)
        symmetrize(D)
        dtheta = np.empty((N, N), self.dtype)
        theta_pass(Y, D, self.r, V, self.nb, self.vnb, theta, dtheta)
        z = self.o2(Y, self.r)
        dtheta += 0.5j*(h @ z - z @ h) + 0.5j*self.o2(Y, self.c)
        return dtheta + 1j*(h @ theta - theta @ h), D
