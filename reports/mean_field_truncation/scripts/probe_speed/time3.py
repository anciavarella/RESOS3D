import sys, time, tracemalloc
import numpy as np
from rlm3d.probe_cubic import Probe
from fast import Fast, pass1, symmetrize, theta_pass
from direct2 import Direct2
from kin2 import kinetic_half2
from evolve_fast import free_inplace
d = np.load("nuc_L4.npz"); h, V, rho, theta = d["h"], d["V"], d["rho"], d["theta"].astype(complex); N = 64
h = np.where(np.abs(h) > 1e-9, h, 0.0)
rng = np.random.default_rng(1)
Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4); Y = Y + Y.transpose(1, 0, 3, 2)
D = np.empty_like(Y); B = np.empty_like(Y)
P = Probe(h, V, rho, 2); F2 = Direct2(h, V, rho)
e, w = P.levels; u = (w*np.exp(-1j*e*0.005)) @ w.conj().T
def best(f, n=4):
    b = 1e9
    for _ in range(n):
        t = time.perf_counter(); f(); b = min(b, time.perf_counter()-t)
    return round(b, 3)
F2.total(theta, Y, D)
l1, r1, l2, r2 = F2.small; out = np.empty((N, N), complex)
for rep in range(2):
    print("present: derivative", best(lambda: P.derivative(theta, Y), 2), "free", best(lambda: P.free(theta, Y, u), 3), flush=True)
    print("kernel: derivative of the interaction", best(lambda: F2.derivative(theta, Y, D)), "= pass1", best(lambda: pass1(Y, D, F2.r, F2.V, F2.n, F2.nb, F2.vnb, theta, F2.rj, F2.rr, l1, r1, l2, r2)),
          "+ symmetrize", best(lambda: symmetrize(D)), "+ theta_pass", best(lambda: theta_pass(Y, D, F2.r, F2.V, F2.nb, F2.vnb, theta, out)), "+ numpy for X; hopping", best(lambda: kinetic_half2(Y, D, F2.hb, F2.hv)),
          "; free with a buffer", best(lambda: free_inplace(Y, B, u)), flush=True)
x = (theta, Y); dt = 0.01
add = lambda a, b, z: tuple(q + z*p for q, p in zip(a, b))
def rk():
    k1 = P.free(*P.derivative(*x), u); y = P.free(*x, u)
    k2 = P.derivative(*add(y, k1, dt/2)); k3 = P.derivative(*add(y, k2, dt/2))
    k4 = P.derivative(*P.free(*add(y, k3, dt), u))
    return add(P.free(*add(add(add(y, k1, dt/6), k2, dt/3), k3, dt/3), u), k4, dt/6)
print("present: one step of evolve", best(rk, 2))
