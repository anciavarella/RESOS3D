"""exp2 with a choice of the classes and less memory. argv: nx ny nz A sets, e.g. 0+E,0+E+En"""
import sys, time
from itertools import combinations_with_replacement, permutations
import numpy as np
from rlm3d.alpha_cubic import averaged_response
from rlm3d.exact_box import ExactNucleus, OpenBox

W = np.arange(0, 80.1, 1.0)
shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
sets = [s.split("+") for s in sys.argv[5].split(",")]
need = {n for s in sets for n in s}
g = (20.0, -15.654); q = (0.0, 0.79, 0.79)
t0 = time.time()
box = OpenBox(shape, 2.0, g); N = box.N
X = ExactNucleus(box, A//4); D = X.D
E, psi = X.ground_state()
theta, right, J = box.probe(q)
rho = X.density(psi)
mean = 4*np.sum(right*rho)
chi = X.act(X.one_body(right), psi) - mean*psi
e, w = X.response(chi); e = e - E
tuples = np.array(list(combinations_with_replacement(range(D), 4)))
srt = np.sort(tuples, axis=1)
eq = (srt[:, 1:] == srt[:, :-1])
# multiplicity 24/prod of factorials of the equal runs
from math import factorial
def multiplicity(s):
    out, run = 24, 1
    for i in range(1, 4):
        if s[i] == s[i-1]:
            run += 1
        else:
            out //= factorial(run); run = 1
    return out//factorial(run)
mult = np.array([multiplicity(s) for s in tuples])
root = np.sqrt(mult)
ix = tuple(tuples.T)
pos = np.zeros((D,)*4, np.int32)
for p in permutations(range(4)):
    pos[tuple(tuples[:, list(p)].T)] = np.arange(len(tuples))
red = lambda v: (v[ix]*root).astype(np.float32)
red64 = lambda v: v[ix]*root
full = lambda r: (r/root)[pos]
print(f"A={A} box {shape} E={E:.3f} dimension {len(tuples)} sym {np.abs(psi - psi.transpose(1, 0, 2, 3)).max():.1e} norm {np.sum(red64(psi)**2):.8f} {time.time()-t0:.0f}s", flush=True)
hops = [(k, m) for k in range(N) for m in range(N)]
mats = {}
for (k, m) in hops:
    a = np.zeros((N, N)); a[k, m] = 1
    mats[(k, m)] = X.one_body(a).real
dens = [(x, x) for x in range(N)]
classes = {"0": [red(psi)], "E": [], "En": [], "Enn": [], "EE": []}
for i, km in enumerate(hops):
    v = X.act(mats[km], psi)
    classes["E"].append(red(v))
    if "En" in need:
        classes["En"] += [red(X.act(mats[d], v)) for d in dens]
    if "Enn" in need:
        for j, d in enumerate(dens):
            u = X.act(mats[d], v)
            classes["Enn"] += [red(X.act(mats[d2], u)) for d2 in dens[j:]]
    if "EE" in need and km[0] != km[1]:
        classes["EE"] += [red(X.act(mats[km2], v)) for km2 in hops[i:] if km2[0] != km2[1]]
print("built", {k: len(v) for k, v in classes.items()}, f"{time.time()-t0:.0f}s", flush=True)
chi_r = red64(chi.real) + 1j*red64(chi.imag)

def ritz(names):
    B = np.array([v for n in names for v in classes[n]])
    G = (B.astype(np.float64) @ B.T.astype(np.float64)) if B.size < 3e8 else np.array([[np.dot(a.astype(np.float64), b) for b in B] for a in B])
    s, U = np.linalg.eigh(G)
    keep = s > 1e-6*s.max()
    T = (U[:, keep]/np.sqrt(s[keep])).T
    Q = np.zeros((keep.sum(), B.shape[1]))
    for a in range(0, B.shape[1], 50000):
        Q[:, a:a + 50000] = T @ B[:, a:a + 50000]
    del B
    # second orthonormalization, since the vectors are stored in single precision
    Q = np.linalg.qr(Q.T)[0].T
    Hs = np.zeros((len(Q),)*2)
    for i, v in enumerate(Q):
        Hs[:, i] = Q @ red64(X.apply(full(v)))
    Hs = (Hs + Hs.T)/2
    ev, u = np.linalg.eigh(Hs)
    c = Q @ chi_r
    inside = np.vdot(c, c).real/w.sum()
    amp = u.T @ c
    return keep.sum(), inside, ev - E, np.abs(amp)**2

for names in sets:
    rank, inside, ee, ww = ritz(names)
    out = [f"{'+'.join(names)}: vectors {sum(len(classes[n]) for n in names)} rank {rank} of {len(tuples)}, chi inside {inside:.6f}, lowest {ee.min():.3f}, mean energy {np.sum(ee*ww)/ww.sum():.2f} (exact {np.sum(e*w)/w.sum():.2f})"]
    for eps in (5, 10, 20):
        S = averaged_response(e, w, W, eps)
        S2 = averaged_response(ee, ww, W, eps)
        out.append(f"eps={eps}: {100*np.abs(S2 - S).max()/S.max():.1f}")
    t = np.arange(0, 1.0001, 0.005)
    d = np.abs(np.exp(-1j*np.outer(t, ee)) @ ww - np.exp(-1j*np.outer(t, e)) @ w)/w.sum()
    late = np.flatnonzero(d > 0.05)
    out.append(f"t05 {t[max(late[0]-1,0)] if len(late) else 'none'} max|dC|/C0 {d.max():.3f}")
    print(*out, f"{time.time()-t0:.0f}s", flush=True)
