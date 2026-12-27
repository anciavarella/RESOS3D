import sys, time
import numpy as np, scipy.fft as sf
from evolve_fast import evolve_fast
d = np.load("nuc_L4.npz"); N = 64; L = 4
h, V, rho, theta = d["h"], d["V"], d["rho"], d["theta"]
one, two = d["one"], d["two"]
ev = np.linalg.eigvalsh(rho)[::-1]
print("rho: trace", np.trace(rho), "eigenvalues", np.round(ev[:12], 6), "number above 1e-3, 1e-6, 1e-9 of the largest:", *(int(np.sum(ev > x*ev[0])) for x in (1e-3, 1e-6, 1e-9)), flush=True)
print("rho: fraction of elements above 1e-3, 1e-6 of the largest", np.mean(np.abs(rho) > 1e-3*np.abs(rho).max()), np.mean(np.abs(rho) > 1e-6*np.abs(rho).max()))
a2 = np.abs(two).ravel(); print("two: fraction of elements above 1e-3, 1e-6 of the largest", np.mean(a2 > 1e-3*a2.max()), np.mean(a2 > 1e-6*a2.max()), flush=True)
dtype = np.dtype(sys.argv[1]); dt = float(sys.argv[2]); steps = round(0.6/dt); analyze = len(sys.argv) > 3
def structure(Y, t):
    a = np.abs(Y).ravel(); m = a.max(); w = a**2; tot = w.sum()
    print(f"t={t:.2f} max|Y| {m:.3e}; fraction of elements above 1e-2, 1e-3, 1e-4 of the largest:", *(round(float(np.mean(a > x*m)), 4) for x in (1e-2, 1e-3, 1e-4)))
    srt = np.sort(w)[::-1]; cs = np.cumsum(srt)/tot; del w, srt
    print("   fraction of elements that carry 99, 99.99, 99.9999 percent of the weight:", *(round(float(np.searchsorted(cs, x)/len(cs)), 4) for x in (0.99, 0.9999, 0.999999)))
    sw = np.zeros(N); big = 0.0; counts = np.zeros(3)
    kk = np.indices((L,)*3).reshape(3, -1)                      # components of the momentum of one index
    for k in range(N):                                          # one value of the first index in the position basis at a time is not possible, so the first index is transformed alone
        pass
    Z = sf.fftn(Y.reshape((L,)*3 + (N, N, N)), axes=(0, 1, 2), workers=2).reshape(N, N, N, N)
    for k in range(N):
        B = Z[k].reshape((L,)*9)
        B = sf.ifftn(sf.fftn(B, axes=(0, 1, 2), workers=2), axes=range(3, 9), workers=2).reshape(N, N, N)
        w3 = np.abs(B)**2
        sec = np.zeros((N, N, N), np.int64)
        for i in range(3):
            K = (kk[i][k] + kk[i][:, None, None] - kk[i][None, :, None] - kk[i][None, None, :]) % L
            sec = sec*L + K
        sw += np.bincount(sec.ravel(), weights=w3.ravel(), minlength=N)
        Z[k] = B
    sw = np.sort(sw)[::-1]/sw.sum()
    print("   weight of the sectors of the total momentum: largest", sw[0], "next", sw[1:4], "sectors for 99, 99.99 percent:", int(np.searchsorted(np.cumsum(sw), 0.99)) + 1, int(np.searchsorted(np.cumsum(sw), 0.9999)) + 1)
    am = np.abs(Z).ravel(); mm = am.max()
    print("   momentum basis: fraction of elements above 1e-2, 1e-3, 1e-4 of the largest:", *(round(float(np.mean(am > x*mm)), 4) for x in (1e-2, 1e-3, 1e-4)))
    del Z, am
    for name, M in (("(k k'),(l l')", Y.transpose(0, 2, 1, 3).reshape(N*N, N*N)), ("(k l),(k' l')", Y.reshape(N*N, N*N))):
        s = np.linalg.svd(M, compute_uv=False); c = np.cumsum(s[::-1]**2)[::-1]/np.sum(s**2)
        print(f"   {name:14s} rank for the discarded weight 1e-4, 1e-6, 1e-8:", *(int(np.sum(c > x)) for x in (1e-4, 1e-6, 1e-8)), "of", len(s), flush=True)
C = []; t0 = time.time()
for i, (th, Y) in enumerate(evolve_fast(h, V, rho, theta, dt, steps, dtype)):
    C.append(np.sum(th*one) + np.dot(Y.ravel(), two.ravel())/2)
    if analyze and i in (round(0.3/dt), round(0.6/dt)):
        t1 = time.time(); structure(Y, i*dt); t0 += time.time() - t1
print(dtype, "dt", dt, "seconds per step", (time.time()-t0)/steps, flush=True)
C = np.array(C); np.save(f"C_L4_{dtype}_{dt}.npy", C)
ref = np.load("C:/Users/Work/Documents/RESOS/RLM3DBasis/data/explore_response_a2_L4_q011_w2_dt0.01_2field.npz")
k = round(dt/0.01*100)
if k >= 100 and k % 100 == 0:
    print("largest |C - stored C|/C(0)", np.abs(C - ref["corr"][::k//100]).max()/abs(C[0]), "C(0)", C[0], ref["corr"][0])
