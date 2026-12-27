"""Projection on the rank 1 space with the exact metric, in chunks of the first index of the state (for 12 and 16 nucleons).
python exp3.py NX NY NZ A [g0 g1]"""
import sys, time
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.alpha_cubic import averaged_response

W = np.arange(0, 80.1, 1.0)
shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
g = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (20.0, -15.654)
q = (0.0, 0.79, 0.79)
t0 = time.time()
box = OpenBox(shape, 2.0, g)
X = ExactNucleus(box, A//4)
N, D = box.N, X.D
# ground state with a small number of Lanczos vectors (memory)
H = LinearOperator((D**4,)*2, matvec=lambda x: X.apply(x.reshape((D,)*4)).ravel(), dtype=float)
start = np.exp(-(X.potential - X.potential.min())/40)
T = np.linalg.eigh(X.T)[1][:, 0]
start = start*np.einsum("a,b,c,d->abcd", T, T, T, T)
e, v = eigsh(H, k=1, which="SA", v0=start.ravel(), tol=1e-9, ncv=8, maxiter=4000)
E, psi = float(e[0]), v[:, 0].reshape((D,)*4)
del v, start
print(f"{shape} A={A} E={E:.3f} dim={D**4} ground state {time.time()-t0:.0f}s residual {np.linalg.norm(X.apply(psi)-E*psi):.2e}", flush=True)
theta, right, J = box.probe(q)
rho = X.density(psi)
mean = 4*np.sum(right*rho)
chi = X.act(X.one_body(right), psi) - mean*psi
ex, wx = X.response(chi)
ex = ex - E
norm = wx.sum()
del chi
mats = np.zeros((N, N, D, D))
for (k, m), (i, j, s) in X.elements.items():
    mats[k, m, i, j] = s
occ = X.occupied
h, V = box.h, box.V


def rest(M, x):
    """M acting on the indices 2 to 4 of x[chunk, b, c, d]."""
    n = x.shape[0]
    out = np.matmul(M, x.reshape(n, D, -1)).reshape(x.shape)
    out += np.matmul(M, x.reshape(n*D, D, -1)).reshape(x.shape)
    out += (x.reshape(-1, D) @ M.T).reshape(x.shape)
    return out


ops = [(l, o) for l in range(N) for o in range(N)]
n_ops = len(ops)
S = np.zeros((n_ops, n_ops)); K = np.zeros((n_ops, n_ops)); ov = np.zeros(n_ops)
# [T, E_ll'] = sum_a h[a, l] E_al' - sum_b h[l', b] E_lb
comm = np.zeros((n_ops, n_ops))
for j, (l, o) in enumerate(ops):
    for a in range(N):
        comm[a*N + o, j] += h[a, l]
        comm[l*N + a, j] -= h[o, a]
size = max(1, int(2.5e8/(n_ops*D**3*8)))
flat = psi.reshape(D, -1)
for lo in range(0, D, size):
    sl = slice(lo, min(lo + size, D))
    x = psi[sl]
    n = x.shape[0]
    b = np.empty((n_ops, n*D**3)); extra = np.empty_like(b)
    for j, (l, o) in enumerate(ops):
        M = mats[l, o]
        bj = (M[sl] @ flat).reshape(x.shape) + rest(M, x)
        u = occ @ (V[l] - V[o])
        Uc = u[sl, None, None, None] + u[None, :, None, None] + u[None, None, :, None] + u[None, None, None, :]
        # E_j (U psi) on the chunk: the part on the first index needs U psi for all values of it
        Ufull_first = (M[sl] * u[None, :]) @ flat          # M[chunk, a] u[a] psi[a, ...]
        rest_u = u[None, :, None, None] + u[None, None, :, None] + u[None, None, None, :]
        EU = Ufull_first.reshape(x.shape) + ((M[sl] @ (flat)).reshape(x.shape))*0   # placeholder, completed below
        # first index: sum_a M[c, a] (u[a] + rest_u) psi[a, ...] = Ufull_first + rest_u * (M psi)
        first = (M[sl] @ flat).reshape(x.shape)
        EU = Ufull_first.reshape(x.shape) + rest_u*first
        # other indices: M on index i of (U psi)[chunk]
        EU += rest(M, Uc*x)
        b[j] = bj.ravel()
        extra[j] = (0.5*Uc*bj + 0.5*EU - 0.5*(V[l, l] - V[o, o])*bj).ravel()
    hb = comm.T @ b + extra
    S += b @ b.T
    K += b @ hb.T
    ov += b @ x.ravel()
    print(f"  chunk {lo} of {D}, {time.time()-t0:.0f}s", flush=True)
np.savez(f"exp3_{'x'.join(map(str, shape))}_A{A}_g{g[0]:g}.npz", S=S, K=K, ov=ov, ex=ex, wx=wx, E=E, rho=rho)
print("asymmetry of K:", np.abs(K - K.T).max()/np.abs(K).max())
Sc = S - np.outer(ov, ov)
K = (K + K.T)/2
s, U = np.linalg.eigh(Sc)
src = right.reshape(-1).astype(complex)
m = [np.sum(wx*ex**k) for k in range(6)]
Sx = {eps: averaged_response(ex, wx, W, eps) for eps in (5, 10, 20)}
for tol in (1e-10, 1e-6):
    keep = s > tol*s.max()
    Tm = U[:, keep]/np.sqrt(s[keep])
    e, Vv = np.linalg.eigh(Tm.T @ K @ Tm)
    w = np.abs(Vv.conj().T @ (Tm.T @ (Sc @ src)))**2
    print(f"projection rank 1 tol {tol:g}: dimension {keep.sum()} of {n_ops}; moments/exact m0..m5:", *[f"{np.sum(w*e**k)/m[k]:.5f}" for k in range(6)])
    print("    errors of S eps=5,10,20:", *[f"{np.abs(averaged_response(e, w, W, eps) - Sx[eps]).max()/Sx[eps].max():.4f}" for eps in (5, 10, 20)])
for k in (2, 3, 4, 6, 8):
    e, w = X.response(X.act(X.one_body(right), psi) - mean*psi, steps=k)
    print(f"Lanczos {k} steps:", *[f"{np.abs(averaged_response(e - E, w, W, eps) - Sx[eps]).max()/Sx[eps].max():.4f}" for eps in (5, 10, 20)])
print(f"total {time.time()-t0:.0f}s")
