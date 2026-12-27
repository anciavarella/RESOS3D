import sys, time
import numpy as np
from rlm3d.alpha_cubic import averaged_response
from evolve_fast import evolve_fast
d = np.load("nuc_L4.npz"); N = 64; L = 4
h, V, rho, theta, one, two, e, w = d["h"], d["V"], d["rho"], d["theta"], d["one"], d["two"], d["e"], d["w"]
c = np.array([(x, y, z) for x in range(L) for y in range(L) for z in range(L)])
index = lambda x: (x % L) @ np.array([L*L, L, 1])
uniform = np.zeros_like(rho)
for R in c:
    i = index(c + R); uniform += rho[np.ix_(i, i)]/N
print("uniform density: trace", np.trace(uniform), "diagonal", uniform[0, 0], "largest change under a translation", np.abs(uniform[np.ix_(index(c + 1), index(c + 1))] - uniform).max())
W = np.arange(0, 80.1, 1.0); dt = 0.01; steps = 40; t = dt*np.arange(steps + 1)
def transform(c, T, eps):
    use = t <= T + 1e-9; tt, cc = t[use], c[use]; ww = np.full(len(tt), tt[1]); ww[[0, -1]] /= 2
    return np.array([-np.imag(-1j*np.sum(ww*np.exp(1j*(x + 1j*eps)*tt)*cc))/np.pi for x in W])
def errors(C):
    return [round(float(np.abs(transform(C, T, eps) - averaged_response(e, w, W, eps)).max()/averaged_response(e, w, W, eps).max()), 3) for T in (0.3, 0.4) for eps in (5, 10, 20)]
C0 = np.load("C_L4_complex128_0.01.npy")[:steps + 1]
print("localized density, errors for T = 0.3 (eps 5, 10, 20) and T = 0.4:", errors(C0))
if len(sys.argv) > 1:
    t0 = time.time(); sec = []
    C = []
    for th, Y in evolve_fast(h, V, uniform, theta, dt, steps):
        C.append(np.sum(th*one) + np.dot(Y.ravel(), two.ravel())/2)
    print("seconds per step (kernel and interaction picture, complex128)", (time.time() - t0)/steps)
    C = np.array(C); np.save("C_L4_uniform.npy", C)
    print("uniform density, errors:", errors(C))
    import scipy.fft as sf
    Z = sf.fftn(Y.reshape((L,)*3 + (N, N, N)), axes=(0, 1, 2), workers=2).reshape(N, N, N, N)
    kk = np.indices((L,)*3).reshape(3, -1); sw = np.zeros(N)
    for k in range(N):
        B = sf.ifftn(sf.fftn(Z[k].reshape((L,)*9), axes=(0, 1, 2), workers=2), axes=range(3, 9), workers=2).reshape(N, N, N)
        sec = np.zeros((N, N, N), np.int64)
        for i in range(3):
            sec = sec*L + (kk[i][k] + kk[i][:, None, None] - kk[i][None, :, None] - kk[i][None, None, :]) % L
        sw += np.bincount(sec.ravel(), weights=(np.abs(B)**2).ravel(), minlength=N)
    sw = np.sort(sw)[::-1]/sw.sum(); print("weight of the sectors of the total momentum at t = 0.4: largest", sw[0], "second", sw[1])
for name in ("rk4", "ck45"):
    print("direct", name, "errors:", errors(np.load(f"C_L4_direct2_{name}_0.01.npy")))
print("complex64, errors:", errors(np.load("C_L4_complex64_0.01.npy")[:steps + 1]))
