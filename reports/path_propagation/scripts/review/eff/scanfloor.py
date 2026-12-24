import numpy as np, time
from numba import njit
from fastmaj import popcnt
@njit
def scan(keys, q):
    n = 0
    for r in range(keys.shape[0]):
        par = popcnt(keys[r, 0] & q[0]) ^ popcnt(keys[r, 1] & q[1]) ^ popcnt(keys[r, 2] & q[2])
        n += par & np.uint64(1)
    return n
@njit
def scan_any(keys, q):
    n = 0
    for r in range(keys.shape[0]):
        if (keys[r, 0] & q[0]) | (keys[r, 1] & q[1]) | (keys[r, 2] & q[2]):
            n += 1
    return n
rng = np.random.default_rng(0)
for n in (16000, 1000000):
    keys = rng.integers(0, 2**63, size=(n, 3)).astype(np.uint64); q = np.array([15, 0, 3 << 20], np.uint64)
    scan(keys, q); scan_any(keys, q)
    reps = max(1, 20000000//n)
    t = time.perf_counter()
    for _ in range(reps): scan(keys, q)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(reps): scan_any(keys, q)
    t2 = time.perf_counter() - t
    print(f"rows {n}: parity scan {t1/reps/n*1e9:.2f} ns/row, support scan {t2/reps/n*1e9:.2f} ns/row")
