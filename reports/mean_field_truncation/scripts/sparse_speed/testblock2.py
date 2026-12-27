import sys, time
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons
from blocklinks import links_block

L, nsteps = int(sys.argv[1]), int(sys.argv[2])
p = lattice_params(4.0, L)
modes = next(iter(product_source(p, point_nucleons(4), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
for _ in range(nsteps):
    X.step()
c, s = np.cos(X.angle), np.sin(X.angle)
keys, x = X.ops[3]
sub = slice(0, min(len(keys), 20000))
for g in (0, len(X.partners) - 1):      # exactness without the floor, on a part of the products
    q = X.partners[g]
    ref = X._list(ss._links(keys[sub], x[sub], q, c, s, 0.0, X.bits)); new = links_block(keys[sub], x[sub], q, c, s, 0.0, X.bits)
    d = dict(zip(ref[0].tolist(), ref[1].tolist()))
    diff = max(abs(v - d.pop(k, 0.0)) for k, v in zip(new[0].tolist(), new[1].tolist()))
    print(f"L={L} floor=0 group {g}: out {len(ref[0])} {len(new[0])} maxdiff {diff:.2e} missing {max([abs(v) for v in d.values()], default=0):.2e}")
# time of the half step with the floor, both chains
for rep in range(2):
    t0 = time.perf_counter(); a = (keys, x)
    for q in X.partners:
        a = X._list(ss._links(*a, q, c, s, X.floor, X.bits))
    t1 = time.perf_counter(); b = (keys, x)
    for q in X.partners:
        b = links_block(*b, q, c, s, X.floor, X.bits)
    t2 = time.perf_counter()
print(f"half step of op 3: in {len(keys)}; present {t1-t0:.3f} s -> {len(a[0])}; block {t2-t1:.3f} s -> {len(b[0])}; ratio {(t1-t0)/(t2-t1):.1f}")
da = dict(zip(a[0].tolist(), a[1].tolist())); db = dict(zip(b[0].tolist(), b[1].tolist()))
ks = set(da) | set(db)
print("norm of difference", np.sqrt(sum(abs(da.get(k, 0) - db.get(k, 0))**2 for k in ks)), "norms", np.linalg.norm(a[1]), np.linalg.norm(b[1]), "max diff", max(abs(da.get(k, 0) - db.get(k, 0)) for k in ks), "floor", X.floor)
