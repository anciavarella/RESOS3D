import time
import numpy as np
from numba import njit, prange
from fast import neighbors, pass1, Fast
from direct2 import kinetic_half

@njit(parallel=True, fastmath=True, cache=True)
def kinetic_half2(Y, D, hb, hv):
    """The same with real coefficients: tmp = sum_j h Y, and D += i tmp."""
    N = Y.shape[0]; z = hb.shape[1]
    for l in prange(N):
        tmp = np.empty((N, N), Y.dtype)
        for k in range(N):
            M = Y[k, l]; Dk = D[k, l]
            x0 = hv[k, 0]
            for q in range(N):
                y0 = x0 - hv[q, 0]
                for p in range(N):
                    tmp[q, p] = y0*M[q, p]
            for j in range(1, z):
                x = hv[k, j]
                if x != 0:
                    Ya = Y[hb[k, j], l]
                    for q in range(N):
                        for p in range(N):
                            tmp[q, p] += x*Ya[q, p]
            for q in range(N):
                for j in range(1, z):
                    x = hv[q, j]
                    if x != 0:
                        a = hb[q, j]
                        for p in range(N):
                            tmp[q, p] -= x*M[a, p]
            for q in range(N):
                for p in range(N):
                    Dk[q, p] += 1j*tmp[q, p]

d = np.load("nuc_L4.npz"); h, V, rho, theta = d["h"], d["V"], d["rho"], d["theta"].astype(complex); N = 64
rng = np.random.default_rng(1)
Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4)
D = np.zeros_like(Y); D2 = np.zeros_like(Y)
h = np.where(np.abs(h) > 1e-9, h, 0.0); hb, hv = neighbors(np.ascontiguousarray(h))
print("neighbors of h", hb.shape, hv[0])
kinetic_half(Y, D, hb, hv); kinetic_half2(Y, D2, hb, hv); print("difference", np.abs(D - D2).max())
def best(f, n=4):
    b = 1e9
    for _ in range(n):
        t = time.perf_counter(); f(); b = min(b, time.perf_counter()-t)
    return round(b, 3)
F = Fast(V, rho); l1, r1, l2, r2 = F.small
print("kinetic_half", best(lambda: kinetic_half(Y, D, hb, hv)), "kinetic_half2", best(lambda: kinetic_half2(Y, D2, hb, hv)), "pass1", best(lambda: pass1(Y, D, F.r, F.V, F.n, F.nb, F.vnb, theta, F.rj, F.rr, l1, r1, l2, r2)))
