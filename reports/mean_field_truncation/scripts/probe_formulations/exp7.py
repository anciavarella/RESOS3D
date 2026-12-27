"""Spectrum of the truncated generator (rank 1 with field, rank 2 with field, with pairs) and the response with all times after the removal of the growth.
python exp7.py NX NY NZ A"""
import sys, time
import numpy as np
from common import *
shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
c = Case(shape, A)
values, pairs = c.expectations()
N, h = c.N, c.box.h
norm = c.w.sum()

def run(form):
    rank = int(form[0])
    P = Probe(h, c.box.V, c.rho, rank, pairs if form == "2:pairs" else None)
    n1, n2 = N*N, (N**4 if rank == 2 else 0)
    M = np.zeros((n1 + n2, n1 + n2), complex)
    def gen(theta, Y):
        d1, d2 = P.derivative(theta, Y)
        d1 = d1 + 1j*(h @ theta - theta @ h)
        if Y is None:
            return d1.ravel()
        d2 = d2 + 1j*(np.einsum("ka,alop->klop", h, Y) + np.einsum("la,kaop->klop", h, Y) - np.einsum("klap,ao->klop", Y, h) - np.einsum("kloa,ap->klop", Y, h))
        return np.concatenate([d1.ravel(), d2.ravel()])
    t0 = time.time()
    for i in range(n1 + n2):
        x = np.zeros(n1 + n2, complex); x[i] = 1
        M[:, i] = gen(x[:n1].reshape(N, N), x[n1:].reshape((N,)*4) if rank == 2 else None)
    lam, V = np.linalg.eig(M)
    x0 = np.zeros(n1 + n2, complex); x0[:n1] = c.theta.ravel()
    coef = np.linalg.solve(V, x0)
    ev = values[0].one.ravel() if rank == 1 else np.concatenate([values[0].one.ravel(), values[0].two.ravel()/2])
    a = (ev @ V)*coef                                  # C(t) = sum a_j exp(lam_j t)
    growth = lam.real
    big = np.abs(a) > 1e-6*norm
    print(f"{form}: dim {n1+n2}, {time.time()-t0:.0f}s; largest growth rate Re(lambda) of all modes {growth.max():.2f} MeV, of the modes with weight {growth[big].max():.2f}; sum of |a_j| with |Re lambda| > 1 MeV: {np.abs(a[np.abs(growth) > 1]).sum()/norm:.3f}, sum a_j {a.sum().real/norm:.4f}")
    def S(lams, amps, eps):
        return np.array([np.sum(amps*(-1/(1j*(w + 1j*eps) + lams))).real for w in W])/np.pi
    for eps in (5, 10, 20):
        Sx = c.S(eps)
        err = lambda Z: np.abs(Z - Sx).max()/Sx.max()
        real = S(1j*lam.imag, a, eps)                       # growth rates set to zero
        for gcut in (0.5, 2.0):
            k = np.abs(growth) < gcut
            drop = S(1j*lam.imag[k], a[k], eps)
            print(f"   eps={eps}: rates set to zero {err(real):.4f}; modes with |Re lambda| > {gcut} removed {err(drop):.4f} (strength kept {a[k].sum().real/norm:.3f}); real parts of the amplitudes with rates zero {err(S(1j*lam.imag, a.real, eps)):.4f}")

for form in sys.argv[5:]:
    run(form)
