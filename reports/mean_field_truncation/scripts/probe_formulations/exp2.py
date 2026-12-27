"""Projection with the metric of the nucleus (rank 1 and optionally rank 2), ERPA (double commutator), and Lanczos with few steps.
python exp2.py NX NY NZ A [rank2:0/1] [g0 g1]"""
import sys, time
import numpy as np
from common import *

shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
rank2 = len(sys.argv) > 5 and sys.argv[5] == "1"
g = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (20.0, -15.654)
c = Case(shape, A, g)
X, psi, N = c.X, c.psi, c.N
dim = psi.size
norm = c.w.sum()
m = [np.sum(c.w*c.e**k) for k in range(6)]
print("exact moments m0..m3:", *[f"{x:.5g}" for x in m[:4]])

# Lanczos with k steps (2k moments exact)
for k in (1, 2, 3, 4, 5, 6, 8, 12):
    e, w = X.response(c.chi, steps=k)
    print(f"Lanczos {k:2d} steps: errors eps=5,10,20:", *[f"{pole_error(c, e - c.E, w, eps):.4f}" for eps in (5, 10, 20)])


def galerkin(B, HB, src, tol=1e-10, label=""):
    """Poles and strengths of the projection of H - E on the span of the columns of B (connected vectors); src = coefficients of the source."""
    S = B.T @ B
    K = B.T @ HB
    K = (K + K.T)/2
    s, U = np.linalg.eigh(S)
    keep = s > tol*s.max()
    T = U[:, keep]/np.sqrt(s[keep])
    e, V = np.linalg.eigh(T.T @ K @ T)
    gsrc = T.T @ (S @ src)
    w = np.abs(V.conj().T @ gsrc)**2
    print(f"{label}: dimension {keep.sum()} of {len(s)}; sum rule {w.sum()/norm:.6f}, m1 {np.sum(w*e)/m[1]:.6f}, m2 {np.sum(w*e**2)/m[2]:.6f}, m3 {np.sum(w*e**3)/m[3]:.6f}, m4 {np.sum(w*e**4)/m[4]:.6f}, m5 {np.sum(w*e**5)/m[5]:.6f}")
    print(f"    errors of S eps=5,10,20:", *[f"{pole_error(c, e, w, eps):.4f}" for eps in (5, 10, 20)])
    return S, K, e, w


t0 = time.time()
b = c.bvecs().reshape(N*N, dim)
ov = b @ psi.ravel()
B = (b - np.outer(ov, psi.ravel())).T                    # columns O_i Psi, connected
HB = np.array([(X.apply(B[:, i].reshape(psi.shape)) - c.E*B[:, i].reshape(psi.shape)).ravel() for i in range(N*N)]).T
src = c.right.reshape(-1)                               # Theta^dag = sum right[k, k'] E_kk'
S, K, e1, w1 = galerkin(B, HB, src.astype(complex), label="projection rank 1")
print(f"   time {time.time()-t0:.0f}s")

# ERPA: M_ij = <[O_i^dag, [H, O_j]]> = K_ij + K_{jbar ibar}, Nm_ij = <[O_i^dag, O_j]> = S_ij - S_{jbar ibar}; unconnected S is needed for the commutator
S_full = b @ b.T
bar = np.arange(N*N).reshape(N, N).T.ravel()
M = K + K[np.ix_(bar, bar)].T
Nm = S_full - S_full[np.ix_(bar, bar)].T
mm, U = np.linalg.eigh(M)
keep = mm > 1e-9*mm.max()
T = U[:, keep]/np.sqrt(mm[keep])
lam, y = np.linalg.eigh(T.T @ Nm @ T)                   # eigenvalues 1/omega
pos = lam > 1e-8
om = 1/lam[pos]
amp = np.sqrt(om)*(y[:, pos].T @ (T.T @ (Nm @ src)))
we = np.abs(amp)**2
print(f"ERPA rank 1: {pos.sum()} positive modes of {keep.sum()}; sum rule {we.sum()/norm:.4f}, m1 {np.sum(we*om)/m[1]:.6f}; lowest energies {np.sort(om)[:4].round(2)} exact {c.e[c.w > 1e-6*norm][:4].round(2)}")
print("    errors of S eps=5,10,20:", *[f"{pole_error(c, om, we, eps):.4f}" for eps in (5, 10, 20)])
big = om < 500
print("    largest ERPA energy", om.max().round(1), " strength above 150 MeV:", (we[om > 150].sum()/norm).round(4))

if rank2:
    t0 = time.time()
    bb = c.bvecs()
    cols = []
    idx = []
    for k in range(N):
        for l in range(N):
            for kp in range(N):
                for lp in range(N):
                    if (k, kp) > (l, lp):
                        continue            # symmetric under the exchange of the two nucleons
                    v = X.act(c.mats[k, kp], bb[l, lp])
                    if kp == l:
                        v = v - bb[k, lp]
                    cols.append(v.ravel().astype(np.float64))
                    idx.append((k, l, kp, lp))
    B2 = np.array(cols)
    B2 -= np.outer(B2 @ psi.ravel(), psi.ravel())
    nrm = np.linalg.norm(B2, axis=1)
    use = nrm > 1e-10
    B2 = (B2[use]/nrm[use, None]).T
    print(f"rank 2 vectors {B2.shape}, {time.time()-t0:.0f}s", flush=True)
    HB2 = np.array([(X.apply(B2[:, i].reshape(psi.shape)) - c.E*B2[:, i].reshape(psi.shape)).ravel() for i in range(B2.shape[1])]).T
    # source: least squares coefficients (Theta^dag Psi lies in the span for a fixed number of nucleons)
    src2, res = np.linalg.lstsq(B2, c.chi.ravel().astype(complex), rcond=None)[:2]
    print("   residual of the source in the span:", np.linalg.norm(B2 @ src2 - c.chi.ravel())/np.linalg.norm(c.chi))
    for tol in (1e-10, 1e-6, 1e-4, 1e-3, 1e-2):
        galerkin(B2, HB2, src2, tol=tol, label=f"projection rank 2, tol {tol:g}")
    print(f"   time {time.time()-t0:.0f}s; dimension of the space of {A} nucleons {dim}")

if len(sys.argv) > 8 and sys.argv[8] == "mid":
    # intermediate space: E_ll' n_x Psi (contains H E_j Psi), N^3 operators
    t0 = time.time()
    occ = X.occupied
    D = X.D
    def nx(x):
        o = occ[:, x]
        return o[:, None, None, None] + o[None, :, None, None] + o[None, None, :, None] + o[None, None, None, :]
    bb = c.bvecs()
    cols = np.array([(nx(x)*bb[l, o]).ravel() for x in range(N) for l in range(N) for o in range(N)])
    cols -= np.outer(cols @ psi.ravel(), psi.ravel())
    nrm = np.linalg.norm(cols, axis=1)
    B3 = (cols[nrm > 1e-10]/nrm[nrm > 1e-10, None]).T
    HB3 = np.array([(X.apply(B3[:, i].reshape(psi.shape)) - c.E*B3[:, i].reshape(psi.shape)).ravel() for i in range(B3.shape[1])]).T
    src3 = np.linalg.lstsq(B3, c.chi.ravel().astype(complex), rcond=None)[0]
    for tol in (1e-10, 1e-6, 1e-4):
        galerkin(B3, HB3, src3, tol=tol, label=f"projection on E_ll' n_x (N^3), tol {tol:g}")
    print(f"   time {time.time()-t0:.0f}s")
