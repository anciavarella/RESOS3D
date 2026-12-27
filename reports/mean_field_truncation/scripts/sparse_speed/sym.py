import sys, itertools
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons
L, n, A = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
p = lattice_params(4.0, L)
modes = next(iter(product_source(p, point_nucleons(A), False)))
X = ss.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
for _ in range(n):
    X.step()
bits = X.bits
def parity(a):
    return (-1)**sum(u > v for u, v in itertools.combinations(a, 2))
def decode(key):
    r = 1
    while key >> (2*r - 1)*bits != r: r += 1
    m = [(key >> bits*i) & ((1 << bits) - 1) for i in range(2*r - 1)][::-1]
    return m[:r - 1], m[r - 1:]
def perm_mode(v, P):
    s, c = divmod(v, 4)
    x = [s//(L*L), (s//L) % L, s % L]
    y = [x[P[0]], x[P[1]], x[P[2]]]
    return 4*((y[0]*L + y[1])*L + y[2]) + c
for j in range(len(X.ops)):
    keys, x = X.ops[j]
    d = dict(zip(keys.tolist(), x.tolist()))
    for P in ((1, 0, 2), (0, 2, 1), (1, 2, 0)):
        worst, missing = 0.0, 0
        for key, v in d.items():
            K, M = decode(key)
            K2, M2 = [perm_mode(u, P) for u in K], [perm_mode(u, P) for u in M]
            sg = parity(K2)*parity(M2)
            k2 = len(M)
            for u in sorted(K2) + sorted(M2): k2 = k2 << bits | u
            w = d.get(k2)
            if w is None: missing += 1; worst = max(worst, abs(v))
            else: worst = max(worst, abs(w - sg*v))
        print(f"op {j} perm {P}: products {len(d)} largest violation {worst:.2e} missing partners {missing}")
    # number of orbits under the six permutations
    seen = set()
    for key in d:
        K, M = decode(key)
        best = None
        for P in itertools.permutations(range(3)):
            k2 = len(M)
            for u in sorted(perm_mode(u, P) for u in K) + sorted(perm_mode(u, P) for u in M): k2 = k2 << bits | u
            best = k2 if best is None else min(best, k2)
        seen.add(best)
    print(f"   orbits {len(seen)}, ratio {len(d)/len(seen):.2f}")
