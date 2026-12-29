"""Rayleigh-Ritz response in the spaces {O |Psi>} for classes of operators O. Tests which class can represent Theta(t) on the state, with the best closure. Writes only to stdout."""
import sys, time
from itertools import combinations_with_replacement, permutations
import numpy as np
from rlm3d.alpha_cubic import averaged_response
from rlm3d.exact_box import ExactNucleus, OpenBox

W = np.arange(0, 80.1, 1.0)
shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
g = (20.0, -15.654); q = (0.0, 0.79, 0.79)
t0 = time.time()
box = OpenBox(shape, 2.0, g); N = box.N
X = ExactNucleus(box, A//4); D = X.D
E, psi = X.ground_state()
print("symmetry of psi", np.abs(psi - psi.transpose(1, 0, 2, 3)).max(), np.abs(psi - psi.transpose(0, 1, 3, 2)).max(), np.abs(psi - psi.transpose(3, 1, 2, 0)).max())
theta, right, J = box.probe(q)
rho = X.density(psi)
mean = 4*np.sum(right*rho)
chi = X.act(X.one_body(right), psi) - mean*psi
e, w = X.response(chi); e = e - E
tuples = np.array(list(combinations_with_replacement(range(D), 4)))
mult = np.array([len(set(permutations(s))) for s in tuples])
root = np.sqrt(mult)
ix = tuple(tuples.T)
pos = np.zeros((D,)*4, np.int64)
for p in permutations(range(4)):
    pos[tuple(tuples[:, list(p)].T)] = np.arange(len(tuples))
red = lambda v: v[ix]*root
full = lambda r: (r/root)[pos]
print("dimension", len(tuples), "check", np.sum(red(psi)**2), flush=True)
hops = [(k, m) for k in range(N) for m in range(N)]
mats = {}
for (k, m) in hops:
    a = np.zeros((N, N)); a[k, m] = 1
    mats[(k, m)] = X.one_body(a).real
Epsi = {km: X.act(mats[km], psi) for km in hops}
dens = [(x, x) for x in range(N)]
classes = {}
classes["0"] = [red(psi)]
classes["E"] = [red(Epsi[km]) for km in hops]
# E n: one hop and one density (n_x E and E n_x differ by rank 1)
classes["En"] = [red(X.act(mats[d], Epsi[km])) for km in hops for d in dens]
classes["Enn"] = []
for km in hops:
    for i, d in enumerate(dens):
        v = X.act(mats[d], Epsi[km])
        for d2 in dens[i:]:
            classes["Enn"].append(red(X.act(mats[d2], v)))
print("E, En, Enn built", time.time() - t0, flush=True)
classes["EE"] = []
for i, km in enumerate(hops):
    for km2 in hops[i:]:
        if km[0] == km[1] or km2[0] == km2[1]:
            continue            # contained in En
        classes["EE"].append(red(X.act(mats[km2], Epsi[km])))
print("EE built", time.time() - t0, {k: len(v) for k, v in classes.items()}, flush=True)
chi_r = red(chi.real) + 1j*red(chi.imag)

def ritz(names):
    B = np.array([v for n in names for v in classes[n]])
    G = B @ B.T
    s, U = np.linalg.eigh(G)
    keep = s > 1e-9*s.max()
    Q = (U[:, keep]/np.sqrt(s[keep])).T @ B            # orthonormal rows
    del B
    HQ = np.array([red(X.apply(full(v))) for v in Q])
    Hs = Q @ HQ.T
    del HQ
    Hs = (Hs + Hs.T)/2
    ev, u = np.linalg.eigh(Hs)
    c = Q @ chi_r
    inside = np.vdot(c, c).real/w.sum()
    amp = u.T @ c
    return keep.sum(), inside, ev - E, np.abs(amp)**2

for names in (["0", "E"], ["0", "E", "En"], ["0", "E", "En", "Enn"], ["0", "E", "En", "EE"], ["0", "E", "En", "EE", "Enn"]):
    if len(sys.argv) > 5 and "+".join(names) not in sys.argv[5:]:
        continue
    rank, inside, ee, ww = ritz(names)
    out = [f"{'+'.join(names)}: vectors {sum(len(classes[n]) for n in names)} rank {rank} of {len(tuples)}, chi inside {inside:.6f}, lowest {ee.min():.3f}, mean energy {np.sum(ee*ww)/ww.sum():.2f} (exact {np.sum(e*w)/w.sum():.2f})"]
    for eps in (5, 10, 20):
        S = averaged_response(e, w, W, eps)
        S2 = averaged_response(ee, ww, W, eps)
        out.append(f"eps={eps}: {100*np.abs(S2 - S).max()/S.max():.1f}")
    # error of C(t)
    t = np.arange(0, 1.0001, 0.005)
    d = np.abs(np.exp(-1j*np.outer(t, ee)) @ ww - np.exp(-1j*np.outer(t, e)) @ w)/w.sum()
    late = np.flatnonzero(d > 0.05)
    out.append(f"t05 {t[max(late[0]-1,0)] if len(late) else 'none'} max|dC|/C0 {d.max():.3f}")
    print(*out, f"{time.time()-t0:.0f}s", flush=True)
