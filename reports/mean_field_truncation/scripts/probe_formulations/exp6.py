"""Projection on the space E_ll' n_x Psi (N^3 operators, contains the rank 1 space and H E_j Psi) for 8 nucleons on 8 sites, in single precision storage."""
import sys, time
import numpy as np
from common import *
shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
c = Case(shape, A)
X, psi, N = c.X, c.psi, c.N
t0 = time.time()
occ = X.occupied
def nx(x):
    o = occ[:, x]
    return o[:, None, None, None] + o[None, :, None, None] + o[None, None, :, None] + o[None, None, None, :]
p = psi.ravel()
cols = []
for l in range(N):
    for o in range(N):
        b = X.act(c.mats[l, o], psi)
        for x in range(N):
            v = (nx(x)*b).ravel()
            v = v - (v @ p)*p
            n = np.linalg.norm(v)
            if n > 1e-8:
                cols.append((v/n).astype(np.float32))
B = np.array(cols)
del cols
n = len(B)
print(f"{n} vectors, {time.time()-t0:.0f}s", flush=True)
S = np.zeros((n, n)); K = np.zeros((n, n))
step = 50000
for lo in range(0, B.shape[1], step):
    x = B[:, lo:lo + step].astype(np.float64)
    S += x @ x.T
for i in range(n):
    v = B[i].astype(np.float64).reshape(psi.shape)
    hv = (X.apply(v) - c.E*v).ravel().astype(np.float32)
    K[:, i] = B @ hv
K = (K + K.T)/2
src = np.linalg.solve(S + 1e-9*np.eye(n)*np.trace(S)/n, B @ c.chi.ravel().real.astype(np.float32)) + 1j*np.linalg.solve(S + 1e-9*np.eye(n)*np.trace(S)/n, B @ c.chi.ravel().imag.astype(np.float32))
print("source residual", np.linalg.norm(B.T @ src.real.astype(np.float32) + 1j*(B.T @ src.imag.astype(np.float32)) - c.chi.ravel())/np.linalg.norm(c.chi))
s, U = np.linalg.eigh(S)
norm = c.w.sum(); m = [np.sum(c.w*c.e**k) for k in range(6)]
for tol in (1e-5, 1e-4, 1e-3):
    keep = s > tol*s.max()
    T = U[:, keep]/np.sqrt(s[keep])
    e, V = np.linalg.eigh(T.T @ K @ T)
    w = np.abs(V.conj().T @ (T.T @ (S @ src)))**2
    print(f"tol {tol:g} dimension {keep.sum()} of {n}: moments/exact", *[f"{np.sum(w*e**k)/m[k]:.4f}" for k in range(6)], "errors eps=5,10,20:", *[f"{pole_error(c, e, w, eps):.4f}" for eps in (5, 10, 20)], flush=True)
print(f"{time.time()-t0:.0f}s")
