import time, sys
import numpy as np
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe
from evolve_fast import evolve_fast
shape = tuple(int(x) for x in sys.argv[1:4]); n = int(sys.argv[4])
box = OpenBox(shape, 2.0, (20.0, -15.654)); X = ExactNucleus(box, n)
E, psi = X.ground_state(); theta, right, J = box.probe((0, 0, 1.12)); rho = X.density(psi)
ex = X.expectation(psi, X.act(X.one_body(right), psi) - 4*np.sum(right*rho)*psi)
P = Probe(box.h, box.V, rho, 2)
dt, steps = 0.01, 60
t = time.time(); ref = [(a.copy(), b.copy()) for a, b in P.evolve(theta, dt, steps)]; t1 = time.time()-t
t = time.time(); new = [(a.copy(), b.copy()) for a, b in evolve_fast(box.h, box.V, rho, theta, dt, steps)]; t2 = time.time()-t
print("N", box.N, "A", 4*n, "Probe.evolve", round(t1, 2), "s, fast", round(t2, 2), "s")
print("largest difference of Y", max(np.abs(a[1]-b[1]).max() for a, b in zip(ref, new)), "of", np.abs(ref[-1][1]).max(), "theta", max(np.abs(a[0]-b[0]).max() for a, b in zip(ref, new)))
C = np.array([ex(*x) for x in ref])
for name, kw in (("complex64", dict(dtype=np.complex64)),):
    C2 = np.array([ex(a.astype(complex), b.astype(complex)) for a, b in evolve_fast(box.h, box.V, rho, theta, dt, steps, **kw)])
    print(name, "largest |dC|/C(0)", np.abs(C2-C).max()/abs(C[0]))
for d2, s2 in ((0.02, 30), (0.03, 20), (0.005, 120)):
    C2 = np.array([ex(*x) for x in evolve_fast(box.h, box.V, rho, theta, d2, s2)])
    k = round(d2/0.01*2)
    Cf = C[::k//2] if d2 >= 0.01 else None
    if Cf is not None: print("dt", d2, "largest |dC|/C(0) against dt = 0.01:", np.abs(C2-Cf).max()/abs(C[0]))
    else: print("dt", d2, "largest |dC|/C(0) of dt = 0.01 against it:", np.abs(C2[::2]-C).max()/abs(C[0]))
np.save(f"Y_box{box.N}_A{4*n}.npy", np.array([r[1] for r in ref[::10]]))
N = box.N
for i in (10, 30, 60):
    Y = ref[i][1]
    for name, M in (("(k k'),(l l')", Y.transpose(0,2,1,3).reshape(N*N, N*N)), ("(k l),(k' l')", Y.reshape(N*N, N*N)), ("k,(l k' l')", Y.reshape(N, -1))):
        s = np.linalg.svd(M, compute_uv=False); c = np.cumsum(s[::-1]**2)[::-1]/np.sum(s**2)
        print(f"t={i*dt:.1f} {name:16s} rank for the discarded weight 1e-4, 1e-6, 1e-8:", *(int(np.sum(c > x)) for x in (1e-4, 1e-6, 1e-8)), "of", len(s))
    a = np.abs(Y).ravel(); print("   fraction of elements above 1e-3, 1e-5 of the largest:", np.mean(a > 1e-3*a.max()), np.mean(a > 1e-5*a.max()))
