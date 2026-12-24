"""Throughput of the dictionary engine in the basis {1, c, c^dag, c^dag c} for c_a(t) with a cutoff of the rank (operator with c^dag)."""
import sys, time
import numpy as np
from common import setup
from rlm3d.trotter import trotter_terms
from rlm3d.prop_opbasis import compile_step, apply_term

l_max, n_r, r_max, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
p, ch, source = setup(l_max, n_r)
t0 = time.perf_counter()
factors = compile_step(trotter_terms(p, 0.005), p.n_modes)
t1 = time.perf_counter()
n_terms = sum(len(f) for f in factors)
n_modes = p.n_modes
op, low = {1 << 0: 1.0 + 0j}, (1 << n_modes) - 1
visits = changed = 0
ta = tb = 0.0
pc = time.perf_counter
for k in range(steps):
    for factor in factors:
        for action in factor:
            a = pc()
            visits += len(op)
            changed += apply_term(op, action, n_modes)
            ta += pc() - a
        a = pc()
        for key in [key for key in op if (key & low).bit_count() > r_max]:
            del op[key]
        tb += pc() - a
    ranks = np.bincount([(key & low).bit_count() for key in op])
    print(f"step {k+1}: products {len(op)} by rank {ranks[1:].tolist()} apply {ta:.1f}s rank cut {tb:.1f}s", flush=True)
print(f"l_max {l_max} n_r {n_r} modes {n_modes} terms/step {n_terms} compile {t1-t0:.1f}s ({(t1-t0)/n_terms*1e3:.2f} ms/term) | {visits:.3e} visits, {changed:.3e} changed ({changed/visits:.3f}), "
      f"{ta/visits*1e9:.0f} ns/visit, {ta/max(changed,1)*1e9:.0f} ns/changed product")
