"""Helium-4 in the periodic box L = 4: projection on the operators of rank 1 with the momentum q (N = 64 operators), with the exact state.
Optionally the space with the density of the other nucleons at the new site and its neighbors (7 N operators).
python exp4.py [mid]"""
import sys, time
import numpy as np
from rlm3d.cubic import CubicParams
from rlm3d.alpha_cubic import Alpha, averaged_response, fit_potential

W = np.arange(0, 80.1, 1.0)
mid = len(sys.argv) > 1 and sys.argv[1] == "mid"
t0 = time.time()
p = CubicParams(2.0, 4, 0.0, 0.0)
g = fit_potential(p, workers=2)
X = Alpha(p, g, 2)
E, f = X.ground_state()
L, N = 4, 64
print(f"g={g} E={E:.3f} {time.time()-t0:.0f}s", flush=True)
x = np.arange(L)
k = X.k
sites = [(a, b, c) for a in range(L) for b in range(L) for c in range(L)]
nbrs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def delta(j, d):
    """Indicator that y_j = d (array over the 9 relative coordinates), j = 0, 1, 2."""
    out = 1.0
    for i in range(3):
        out = out*(x[k[3*j + i]] == d[i] % L)
    return out


def eq(m, j, d):
    """Indicator that y_m - y_j = d."""
    out = 1.0
    for i in range(3):
        out = out*((x[k[3*m + i]] - x[k[3*j + i]] - d[i]) % L == 0)
    return out


for q in (((0, 1, 1), (1, 1, 1)) if mid else ((0, 0, 1), (0, 1, 1), (1, 1, 1))):
    t1 = time.time()
    T = X.kinetic(q)
    e, w = X.response(f, q)
    e = e - E
    phase = lambda j: np.exp(2j*np.pi*sum(q[i]*x[k[3*j + i]] for i in range(3))/L)
    pf = [phase(j)*f for j in range(3)]
    B = np.empty((f.size, N*(8 if mid else 1)), np.complex64 if mid else complex); col = 0
    for r in sites:
        # particle 1 moved by r: exp(-i q r) f(y + r); roll by -r in all relative coordinates
        terms = [np.exp(-2j*np.pi*np.dot(q, r)/L)*np.roll(f, [-r[i % 3] for i in range(9)], axis=tuple(range(9)))]
        # particle j + 2 moved: shift of exp(i q y_j) f along y_j by r
        terms += [np.roll(pf[j], r, axis=(3*j, 3*j + 1, 3*j + 2)) for j in range(3)]
        B[:, col] = sum(terms).ravel(); col += 1
        if mid:
            for d in nbrs:
                # number of the other nucleons at the new site of the moved nucleon plus d
                c0 = sum(delta(m, d) for m in range(3))                                        # particle 1 at the origin, others at y = d
                out = terms[0]*c0
                for j in range(3):
                    # particle 1 at y_j + d = 0, others at y_m = y_j + d
                    cj = delta(j, [-z for z in d])
                    for m in range(3):
                        if m != j:
                            cj = cj + eq(m, j, d)
                    out = out + terms[j + 1]*cj
                B[:, col] = out.ravel(); col += 1
    if mid:
        nrm = np.linalg.norm(B, axis=0)
        assert nrm.min() > 1e-6
        B /= nrm
        nrm0 = nrm[0]
    n = B.shape[1]
    S = np.zeros((n, n), complex)
    for lo in range(0, B.shape[0], 32768):
        xx = B[lo:lo + 32768].astype(complex)
        S += xx.conj().T @ xx
    K = np.zeros((n, n), complex)
    for i in range(n):
        hv = (X.apply(B[:, i].astype(complex), T) - E*B[:, i].reshape(X.shape)).ravel()
        K[:, i] = np.conj(B.T @ np.conj(hv.astype(B.dtype)))
    K = (K + K.conj().T)/2
    src = np.eye(n)[0].astype(complex)*(nrm0 if mid else 1.0)
    s, U = np.linalg.eigh(S)
    m = [np.sum(w*e**j) for j in range(6)]
    for tol in ((1e-4, 1e-3) if mid else (1e-10, 1e-6)):
        keep = s > tol*s.max()
        Tm = U[:, keep]/np.sqrt(s[keep])
        ev, Vv = np.linalg.eigh(Tm.conj().T @ K @ Tm)
        wt = np.abs(Vv.conj().T @ (Tm.conj().T @ (S @ src)))**2
        errs = []
        for eps in (5, 10, 20):
            Sx = averaged_response(e, w, W, eps)
            errs.append(np.abs(averaged_response(ev, wt, W, eps) - Sx).max()/Sx.max())
        print(f"q={q} tol {tol:g}: dimension {keep.sum()} of {n}; moments/exact m0..m5:", *[f"{np.sum(wt*ev**j)/m[j]:.4f}" for j in range(6)], "| errors eps=5,10,20:", *[f"{z:.4f}" for z in errs], f"| lowest pole {ev.min():.2f} exact {e[w > 1e-8*w.sum()].min():.2f}", flush=True)
    for steps in (2, 3, 4, 6, 8, 12):
        el, wl = X.response(f, q, steps=steps)
        errs = []
        for eps in (5, 10, 20):
            Sx = averaged_response(e, w, W, eps)
            errs.append(np.abs(averaged_response(el - E, wl, W, eps) - Sx).max()/Sx.max())
        print(f"   Lanczos {steps} steps:", *[f"{z:.4f}" for z in errs])
    print(f"   {time.time()-t1:.0f}s", flush=True)
