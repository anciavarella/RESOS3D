"""Profile of the Majorana dictionary engine: time per row visit and split scan/update/truncate."""
import time, sys, cProfile, pstats
import numpy as np
from common import setup
from rlm3d.trotter import trotter_step
from rlm3d import prop_dict
from rlm3d.prop_dict import compile_step, propagate, initial_operator, rotate, truncate
from rlm3d.records import TruncationRecord

l_max, n_r, delta, steps = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
t0 = time.perf_counter()
p, ch, source = setup(l_max, n_r)
t1 = time.perf_counter()
step = trotter_step(p, 0.005)
t2 = time.perf_counter()
f = compile_step(step)
t3 = time.perf_counter()
n_rot = sum(len(x) for x in f)
n_quad = sum(1 for x in f for g in x if g.mask.bit_count() == 2)
print(f"modes {p.n_modes} factors {len(f)} rotations {n_rot} quadratic {n_quad} | setup {t1-t0:.2f}s trotter_step {t2-t1:.2f}s compile {t3-t2:.2f}s")

# manual loop with timers
op = initial_operator(source)
rec = TruncationRecord()
ts = tt = 0.0
visits = 0; anti_tot = 0
pc = time.perf_counter
for k in range(steps):
    for factor in f:
        for g in factor:
            a = pc()
            visits += len(op)
            n_anti, n_new = rotate(op, g)
            b = pc()
            anti_tot += n_anti
            if n_anti:
                truncate(op, delta, None, rec)
            c = pc()
            ts += b - a; tt += c - b
    print(f"step {k+1} rows {len(op)} rotate {ts:.2f}s truncate {tt:.2f}s visits {visits:.3e} anti {anti_tot:.3e}", flush=True)
print(f"rotate: {ts/visits*1e9:.1f} ns per row visit ; truncate {tt/visits*1e9:.1f} ns per row visit; total {(ts+tt)/visits*1e9:.1f} ns; row visits/s {visits/(ts+tt):.3e}")
print(f"anti fraction {anti_tot/visits:.3f}")
