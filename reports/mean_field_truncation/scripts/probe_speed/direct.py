"""Prototype without the interaction picture: the hopping is part of the derivative (scratch)."""
import numpy as np
from numba import njit, prange
from fast import Fast, neighbors

@njit(parallel=True, fastmath=True, cache=True)
def kinetic_pass(Y, D, hb, hv):
    N = Y.shape[0]; z = hb.shape[1]
    for k in prange(N):
        for l in range(N):
            M = Y[k, l]; Dk = D[k, l]
            for j in range(z):
                x = hv[k, j]
                if x != 0:
                    Ya = Y[hb[k, j], l]
                    for q in range(N):
                        for p in range(N):
                            Dk[q, p] += 1j*x*Ya[q, p]
                x = hv[l, j]
                if x != 0:
                    Ya = Y[k, hb[l, j]]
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
            for j in range(z):
                for q in range(N):
                    for p in range(N):
                        Dk[q, p] -= 1j*hv[p, j]*M[q, hb[p, j]]

class Direct(Fast):
    def __init__(self, h, V, rho, dtype=np.complex128):
        super().__init__(V, rho, dtype)
        self.h = np.ascontiguousarray(h, float)
        self.hb, self.hv = neighbors(self.h)
    def total(self, theta, Y, D):
        dtheta, D = self.derivative(theta, Y, D)
        kinetic_pass(Y, D, self.hb, self.hv)
        return dtheta + 1j*(self.h @ theta - theta @ self.h), D

A = [0, -567301805773/1357537059087, -2404267990393/2016746695238, -3550918686646/2091501179385, -1275806237668/842570457699]
B = [1432997174477/9575080441755, 5161836677717/13612068292357, 1720146321549/2090206949498, 3134564353537/4481467310338, 2277821191437/14882151754819]

def evolve_direct(h, V, rho, theta0, dt, n_steps, dtype=np.complex128, scheme="rk4"):
    """rk4 uses 4 arrays here, and ck45 uses 3 (2 with a kernel that adds to the register)."""
    N = len(h); F = Direct(h, V, rho, dtype)
    th = theta0.astype(dtype); Y = np.zeros((N,)*4, dtype); K = np.empty_like(Y)
    if scheme == "rk4":
        ACC, S = np.empty_like(Y), np.empty_like(Y)
    else:
        dU = np.zeros_like(Y); dth = np.zeros_like(th)
    for i in range(n_steps + 1):
        yield th, Y
        if i == n_steps:
            return
        if scheme == "rk4":
            kt, _ = F.total(th, Y, K)
            np.multiply(K, dt/6, out=ACC); ACC += Y; acct = th + dt/6*kt
            np.multiply(K, dt/2, out=S); S += Y
            kt, _ = F.total(th + dt/2*kt, S, K); acct += dt/3*kt
            np.multiply(K, dt/2, out=S); S += Y; K *= dt/3; ACC += K
            kt, _ = F.total(th + dt/2*kt, S, K); acct += dt/3*kt
            np.multiply(K, dt, out=S); S += Y; K *= dt/3; ACC += K
            kt, _ = F.total(th + dt*kt, S, K)
            K *= dt/6; np.add(ACC, K, out=Y); th = acct + dt/6*kt
        else:
            for a, b in zip(A, B):
                kt, _ = F.total(th, Y, K)
                dU *= a; K *= dt; dU += K; dth = a*dth + dt*kt
                np.multiply(dU, b, out=K); Y += K; th = th + b*dth
