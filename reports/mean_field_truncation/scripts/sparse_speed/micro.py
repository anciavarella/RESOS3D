import time
import numpy as np
from numba import njit
import rlm3d.separate_sparse as ss
from rlm3d.separate_sparse import _decode, _encode, _add, _new
from rlm3d.cubic import lattice_params, product_source, point_nucleons
@njit
def codec(keys, bits):
    K, M = np.zeros(16, np.int64), np.zeros(16, np.int64)
    s = 0
    for e in range(len(keys)):
        r = _decode(keys[e], bits, K, M)
        s ^= _encode(K, r - 1, M, r, bits)
    return s
@njit
def hashonly(keys, x, rep):
    tab, val = _new(len(keys)); n = 0
    for j in range(rep):
        for e in range(len(keys)):
            tab, val, n = _add(tab, val, n, keys[e], x[e])
    return n
p = lattice_params(4.0, 3)
modes = next(iter(product_source(p, point_nucleons(4), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
for _ in range(13):
    X.step()
keys, x = X._kinetic(X.ops[3], X.partners)
codec(keys[:10], X.bits); hashonly(keys[:10], x[:10], 1)
n = len(keys)
t = time.perf_counter(); codec(keys, X.bits); t1 = time.perf_counter() - t
t = time.perf_counter(); hashonly(keys, x, 32); t2 = time.perf_counter() - t
t = time.perf_counter(); np.argsort(keys); t3 = time.perf_counter() - t
t = time.perf_counter(); ss._links(keys, x, X.partners[0], 0.99, 0.1, X.floor, X.bits); t4 = time.perf_counter() - t
print(f"n={n}: decode+encode {1e9*t1/n:.0f} ns/product; 32 hash adds {1e9*t2/n:.0f} ns/product ({1e9*t2/n/32:.0f} ns each); argsort {1e9*t3/n:.0f} ns/product; _links {1e9*t4/n:.0f} ns/product")
