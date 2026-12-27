import sys, time, tracemalloc
import numpy as np
from rlm3d.probe_cubic import Probe
N = int(sys.argv[1]); L = round(N**(1/3))
rng = np.random.default_rng(0)
# periodic cubic lattice h and V
c = np.array([(x,y,z) for x in range(L) for y in range(L) for z in range(L)])
d = np.abs(c[:,None]-c[None]); d = np.minimum(d, L-d).sum(-1)
h = 5.18*(6*(d==0) - (d==1)); V = 19.7*(d==0) - 26.4*(d==1)
A = rng.normal(size=(N,N)); rho = A@A.T/N/N
Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4); Y = Y + Y.transpose(1,0,3,2)
theta = rng.normal(size=(N,N)) + 0j
G = rng.normal(size=(N,)*4); G = G + G.transpose(1,0,3,2); G = G + G.transpose(2,3,0,1)
P = Probe(h, V, rho, 2, G if len(sys.argv) > 2 else None)
def run(name, f, rep=1):
    tracemalloc.start(); tracemalloc.reset_peak(); b = tracemalloc.get_traced_memory()[0]
    t = time.perf_counter()
    for _ in range(rep): out = f()
    t = (time.perf_counter()-t)/rep
    peak = tracemalloc.get_traced_memory()[1] - b; tracemalloc.stop()
    print(f"{name:28s} {t:8.3f} s   peak extra {peak/Y.nbytes:5.2f} arrays of N^4 ({peak/2**20:.0f} MB)", flush=True)
    return out
print("N", N, "Y", Y.nbytes/2**20, "MB")
V_, s = V, np.arange(N)
def dyline():
    dY = 1j*Y*(V_[:, :, None, None] - V_[None, None, :, :])
    lead = 1j*theta[None]*(V_[:, :, None] - V_[:, None, :])
    dY[:, s, :, s] += lead; dY[s, :, s, :] += lead
    return dY
run("dY line", dyline)
W = run("field_two", lambda: P.field_two(Y))
run("  _spectator", lambda: P._spectator(Y))
run("  einsum Y.r (one of 4)", lambda: np.einsum("klop,qo->klqp", Y, rho, optimize=True))
run("  einsum Y.r axis0", lambda: np.einsum("olqp,ok->klqp", Y, rho, optimize=True))
run("one_from_two", lambda: P.one_from_two(W))
if P.pairs is not None: run("one_from_three", lambda: P.one_from_three(Y))
del W
run("derivative", lambda: P.derivative(theta, Y))
e, w = P.levels; u = (w*np.exp(-1j*e*0.005)) @ w.conj().T
run("free", lambda: P.free(theta, Y, u))
def step():
    g = P.evolve(theta, 0.01, 1); next(g)
    P2 = g  # first yields zero Y; instead do a manual step from (theta, Y)
run_step = None
x = (theta, Y); dt = 0.01
add = lambda a, b, z: tuple(q + z*p for q, p in zip(a, b))
def rk():
    k1 = P.free(*P.derivative(*x), u); y = P.free(*x, u)
    k2 = P.derivative(*add(y, k1, dt/2)); k3 = P.derivative(*add(y, k2, dt/2))
    k4 = P.derivative(*P.free(*add(y, k3, dt), u))
    return add(P.free(*add(add(add(y, k1, dt/6), k2, dt/3), k3, dt/3), u), k4, dt/6)
run("full RK4 step", rk)
