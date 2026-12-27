import sys, time
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons
L, n = int(sys.argv[1]), int(sys.argv[2])
p = lattice_params(4.0, L)
modes = next(iter(product_source(p, point_nucleons(4), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
for _ in range(n):
    X.step()
ops = [X._kinetic(op, X.partners) for op in X.ops]
rho = np.zeros((p.n_modes,)*2, complex)
for op in ops[:3]:
    phi = X._orbital(op); rho += np.outer(phi, phi.conj())
keys, x = ops[3]
print("L", L, "products after the half step", len(keys), "of them >= delta", np.sum(np.abs(x) >= 1e-4), "rank 3:", np.sum(keys >> 5*X.bits == 3), "nonzero rho", np.count_nonzero(rho))
for field, fl in ((True, X.floor/X.dt), (False, X.floor/X.dt), (True, 0.0)):
    for rep in range(2):
        t = time.perf_counter(); out = ss._derivative(keys, x, *X.generator, 3, field, rho, fl, X.bits); dt = time.perf_counter() - t
    print(f"  field {field} floor {fl:g}: {dt:.3f}s out {out[2]} cap {out[0].shape[0]} ns/in {1e9*dt/len(keys):.0f}")
big = np.abs(x) >= 1e-4
t = time.perf_counter(); out = ss._derivative(keys[big], x[big], *X.generator, 3, True, rho, X.floor/X.dt, X.bits); dt = time.perf_counter() - t
print(f"  only products >= delta: {dt:.3f}s out {out[2]}")
