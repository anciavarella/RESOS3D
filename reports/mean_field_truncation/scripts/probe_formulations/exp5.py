"""Rank 1 projection: (1) statistical noise of a sampled metric, (2) approximate state (determinant times pair functions).
python exp5.py NX NY NZ A"""
import sys, time
import numpy as np
from common import *
from rlm3d.probe_cubic import hartree_fock

shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
c = Case(shape, A)
X, N = c.X, c.N


def solve(S, K, src, tol):
    s, U = np.linalg.eigh(S)
    keep = s > tol*s.max()
    T = U[:, keep]/np.sqrt(s[keep])
    e, V = np.linalg.eigh(T.T @ K @ T)
    w = np.abs(V.conj().T @ (T.T @ (S @ src)))**2
    return e, w, keep.sum()


def matrices(psi, E):
    b = np.array([[X.act(c.mats[l, o], psi) for o in range(N)] for l in range(N)]).reshape(N*N, -1)
    hb = np.array([(X.apply(v.reshape(psi.shape)) - E*v.reshape(psi.shape)).ravel() for v in b])
    return b, hb


src = c.right.reshape(-1).astype(complex)
b, hb = matrices(c.psi, c.E)
p = c.psi.ravel()
ov = b @ p
S0, K0 = b @ b.T - np.outer(ov, ov), b @ hb.T
print("exact metric:", *[f"{pole_error(c, *solve(S0, (K0 + K0.T)/2, src, 1e-10)[:2], eps):.4f}" for eps in (5, 10, 20)])
# (1) sampling with the guiding density psi^2/2 + sum_i b_i^2/(2 sum |b_i|^2)
guide = 0.5*p**2 + 0.5*(b**2).sum(axis=0)/np.sum(b**2)
rng = np.random.default_rng(0)
for ns in (1000, 10000, 100000, 1000000):
    for tol in (1e-2, 1e-3, 1e-4):
        errs = []
        for seed in range(4):
            idx = rng.choice(len(p), size=ns, p=guide/guide.sum())
            wgt = 1/np.sqrt(guide[idx])
            f, gg, pp = b[:, idx]*wgt, hb[:, idx]*wgt, p[idx]*wgt
            Z = np.mean(pp**2)
            o = f @ pp/ns/Z
            S = f @ f.T/ns/Z - np.outer(o, o)
            K = f @ gg.T/ns/Z
            e, w, d = solve(S, (K + K.T)/2, src, tol)
            errs.append([pole_error(c, e, w, eps) for eps in (5, 10, 20)])
        errs = np.array(errs)
        print(f"samples {ns:8d} tol {tol:g} dim {d}: errors eps=5,10,20 (mean, max of 4 seeds):", *[f"{errs[:, i].mean():.4f} {errs[:, i].max():.4f} |" for i in range(3)], flush=True)

# (2) approximate state
if A in (4, 16):
    n = A//4
    phi, E_HF = min((hartree_fock(c.box.h, c.box.V, n, s) for s in [c.rho]), key=lambda x: x[1])
    E_c, psi_c, _, _ = min((X.correlated_state(y) for y in (phi, np.linalg.eigh(c.box.h)[1][:, :n])), key=lambda x: x[0])
    print(f"correlated state: E {E_c:.3f} exact {c.E:.3f} overlap {abs(np.sum(psi_c*c.psi)):.4f}")
    b, hb = matrices(psi_c, E_c)
    p = psi_c.ravel()
    Q = lambda M: M - np.outer(M @ p, p)
    bc = Q(b)
    hbc = np.array([(X.apply(v.reshape(psi_c.shape)) - E_c*v.reshape(psi_c.shape)).ravel() for v in bc])
    S, K = bc @ bc.T, bc @ hbc.T
    for tol in (1e-10, 1e-6, 1e-3):
        e, w, d = solve(S, (K + K.T)/2, src, tol)
        print(f"approximate state, symmetric form, tol {tol:g} dim {d}: lowest pole {e.min():.2f}; errors:", *[f"{pole_error(c, e, w, eps):.4f}" for eps in (5, 10, 20)])
