import sys, time, tracemalloc
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.separate_cubic import SeparateOperators
from rlm3d.cubic import lattice_params, product_source, point_nucleons
L, A, delta, n = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
p = lattice_params(4.0, L)
modes = next(iter(product_source(p, point_nucleons(A), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 2, "separate", delta, 0.1)
X.step(); X.vacuum_element(modes)
X = ss.SparseOperators(p, modes[::-1], 0.01, 2, "separate", delta, 0.1)
t0 = time.perf_counter()
for k in range(n):
    X.step()
t1 = time.perf_counter(); c = X.vacuum_element(modes); t2 = time.perf_counter()
tot = sum(len(o[0]) for o in X.ops)
print(f"sparse rank 2 L={L} A={A} delta={delta:g}: {n} steps {t1-t0:.2f}s, last counts {X.counts[-1]}, total stored {tot} ({24*tot/1e6:.2f} MB), dense would store {5*L**9*16*(A-1)/1e6:.0f} MB per copy; vac {t2-t1:.3f}s C={c:.6f}")
if len(sys.argv) > 5:
    D = SeparateOperators(p, modes[::-1], 2, "separate")
    t0 = time.perf_counter()
    for k in range(n):
        D.step(0.01)
    t1 = time.perf_counter(); cd = D.vacuum_element(modes)
    print(f"dense: {n} steps {t1-t0:.2f}s stored {D.stored} C={cd:.6f} diff {abs(c-cd):.2e}")
