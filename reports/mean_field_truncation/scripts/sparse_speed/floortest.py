import sys, time
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons
from blocklinks import links_block
p = lattice_params(4.0, 2)
modes = next(iter(product_source(p, point_nucleons(4), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
for _ in range(12):
    X.step()
c, s = np.cos(X.angle), np.sin(X.angle)
keys, x = X.ops[3]
def chain(f, floor):
    a = (keys, x)
    for q in X.partners:
        a = f(*a, q, c, s, floor, X.bits)
    return dict(zip(a[0].tolist(), a[1].tolist()))
ex = chain(links_block, 0.0)
print("exact half step:", len(keys), "->", len(ex))
def dist(d, delta=0.0):
    ks = set(d) | set(ex)
    v = np.array([d.get(k, 0) - ex.get(k, 0) for k in ks]); w = np.array([abs(ex.get(k, 0)) for k in ks])
    return np.linalg.norm(v), np.abs(v).max(), np.linalg.norm(v[w >= delta]), 
small = np.sqrt(sum(abs(v)**2 for v in ex.values() if abs(v) < 1e-4))
print("norm of exact entries below delta (removed at the end of the step anyway):", small, " number above delta:", sum(abs(v) >= 1e-4 for v in ex.values()))
for fl in (0.3, 0.1, 0.03, 0.01):
    t0 = time.perf_counter(); a = chain(lambda *z: X._list(ss._links(*z)), fl*1e-4); t1 = time.perf_counter(); b = chain(links_block, fl*1e-4); t2 = time.perf_counter()
    da, db = dist(a, 1e-4), dist(b, 1e-4)
    print(f"floor {fl}: present n={len(a)} {t1-t0:.2f}s err norm {da[0]:.2e} max {da[1]:.2e} on kept {da[2]:.2e} | block n={len(b)} {t2-t1:.2f}s err norm {db[0]:.2e} max {db[1]:.2e} on kept {db[2]:.2e}")
