import sys, time
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons
L, A, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
p = lattice_params(4.0, L)
modes = next(iter(product_source(p, point_nucleons(A), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
for _ in range(n):
    X.step()
X.vacuum_element(modes)
f = ss._apply
def g(states, y, n_s, *rest):
    t = time.perf_counter(); out = f(states, y, n_s, *rest); dt = time.perf_counter() - t
    v = np.abs(out[1][out[0] != 0]); m = v.max() if len(v) else 0
    print(f"  apply to {n_s} nucleons: in {len(states)} out {out[2]} cap {out[0].shape[0]} {dt:.3f}s; out above 1e-4 max: {np.sum(v > 1e-4*m)}, above 1e-6 max: {np.sum(v > 1e-6*m)}; terms of op {len(rest[2])}")
    return out
ss._apply = g
t = time.perf_counter(); c = X.vacuum_element(modes); print(f"L={L} A={A} step {n}: vacuum_element {time.perf_counter()-t:.3f}s C={c:.6f} counts last {X.counts[-1]}")
