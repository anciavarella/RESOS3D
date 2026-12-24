"""Profile of pair_powers: exact state, coefficients (two-sided evolution), and the product."""
import sys, time, cProfile, pstats, io
from dataclasses import replace
import numpy as np
from rlm3d.basis import Params
from rlm3d.pair_powers import PairPowers
from rlm3d.tuning import scattering_couplings

a, n_r, l_max, pairs, rank, T, dt = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
p = scattering_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
t0 = time.perf_counter()
B = PairPowers(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t), pairs)
n = round(T/dt)
t1 = time.perf_counter()
x = B.source(pairs); y = x.ravel().astype(complex)
for k in range(n + 1):
    y = B.evolve(y, (pairs, pairs), dt/2)
t2 = time.perf_counter()
print(f"D {B.D} init {t1-t0:.2f}s exact state of {pairs} pairs dim {y.size}: {t2-t1:.2f}s for {n+1} half steps")
tc = tp = 0.0
gen = B.coefficients(dt/2, n, rank)
pr = cProfile.Profile()
per = []
while True:
    ta = time.perf_counter(); pr.enable()
    try:
        terms = next(gen)
    except StopIteration:
        pr.disable(); break
    pr.disable(); tb = time.perf_counter()
    z = B.power({q: R for q, R in terms.items() if sum(q) + 2 <= rank}, pairs)
    tcc = time.perf_counter()
    tc += tb - ta; tp += tcc - tb; per.append(tb - ta)
print(f"coefficients {tc:.2f}s (first {per[0]:.3f}s, step 1 {per[1]:.3f}s, last {per[-1]:.3f}s) product {tp:.2f}s; sizes", {q: R.shape for q, R in terms.items()})
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(8); print(s.getvalue()[:2500])
