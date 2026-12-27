import sys, time
import numpy as np
from rlm3d.probe_cubic import Probe
from fast import Fast, free_kron, free2
rng = np.random.default_rng(1)
def lattice(shape, periodic):
    c = np.array([(x,y,z) for x in range(shape[0]) for y in range(shape[1]) for z in range(shape[2])])
    d = np.abs(c[:,None]-c[None])
    if periodic: d = np.minimum(d, np.array(shape)-d)
    d = d.sum(-1)
    return c, d
def one_dim(n, periodic, t=5.18):
    h = np.zeros((n,n))
    for i in range(n):
        h[i,i] += 2*t
        for j in ((i+1)%n, (i-1)%n) if periodic else (i+1, i-1):
            if 0 <= j < n: h[i,j] -= t
    return h
for shape, periodic, g in (((3,3,3), True, (19.7,-26.4)), ((2,2,3), False, (0.0,-9.978)), ((2,2,2), False, (20,-15.654))):
    c, d = lattice(shape, periodic); N = len(c)
    hs = [one_dim(n, periodic) for n in shape]
    I = [np.eye(n) for n in shape]
    h = np.kron(np.kron(hs[0], I[1]), I[2]) + np.kron(np.kron(I[0], hs[1]), I[2]) + np.kron(np.kron(I[0], I[1]), hs[2])
    V = g[0]*(d==0) + g[1]*(d==1)*1.0
    if periodic and min(shape) == 3: pass
    A = rng.normal(size=(N,N)); rho = A@A.T/N/N
    Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4); Y = Y + Y.transpose(1,0,3,2)
    theta = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
    P = Probe(h, V, rho, 2)
    t0, Y0 = P.derivative(theta, Y)
    F = Fast(V, rho)
    D = np.empty_like(Y)
    t1, Y1 = F.derivative(theta, Y, D)
    print(shape, periodic, "dY", np.abs(Y1-Y0).max()/np.abs(Y0).max(), "dtheta", np.abs(t1-t0).max()/np.abs(t0).max())
    e, w = P.levels; u = (w*np.exp(-1j*e*0.005)) @ w.conj().T
    us = []
    for x in hs:
        ee, ww = np.linalg.eigh(x); us.append((ww*np.exp(-1j*ee*0.005)) @ ww.conj().T)
    print("  u kron", np.abs(np.kron(np.kron(us[0], us[1]), us[2]) - u).max())
    _, Yf = P.free(theta, Y, u)
    Yk = free_kron(Y.copy(), us, shape)
    print("  free", np.abs(Yk - Yf).max()/np.abs(Yf).max())
    Yk = free2(Y.copy(), us)
    print("  free2", np.abs(Yk - Yf).max()/np.abs(Yf).max())
