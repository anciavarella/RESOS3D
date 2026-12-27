import sys, time, collections
import numpy as np
import rlm3d.separate_sparse as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons

L, A, delta, nsteps = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
spread = len(sys.argv) > 5 and sys.argv[5] == "spread"
a, dt, floor = 4.0, 0.01, 0.1
p = lattice_params(a, L)
if spread:
    nuc = [((0, 0, 0), 0), ((0, 1, 1), 1), ((1, 0, 1), 3), ((1, 1, 0), 2)]
else:
    nuc = point_nucleons(A)
modes = next(iter(product_source(p, nuc, False)))

T = collections.defaultdict(float); N = collections.defaultdict(int); IN = collections.defaultdict(int); OUT = collections.defaultdict(int)
PEAK = dict(n=0, cap=0)
def wrap(name):
    f = getattr(ss, name)
    def g(*args):
        t = time.perf_counter(); out = f(*args); T[name] += time.perf_counter() - t; N[name] += 1
        if name == "_collect":
            IN[name] += args[2]; OUT[name] += len(out[0])
        else:
            IN[name] += len(args[0]) + (len(args[2]) if name == "_sum" else 0); OUT[name] += out[2]
            PEAK["n"] = max(PEAK["n"], out[2]); PEAK["cap"] = max(PEAK["cap"], out[0].shape[0])
        return out
    setattr(ss, name, g)
# warm up compile
X = ss.SparseOperators(p, modes[::-1], dt, 3, "separate", delta, floor)
X.step(); X.vacuum_element(modes)
for nm in ("_links", "_derivative", "_exact_interaction", "_sum", "_collect", "_apply"):
    wrap(nm)
X = ss.SparseOperators(p, modes[::-1], dt, 3, "separate", delta, floor)
tv = 0
for k in range(nsteps):
    T.clear(); N.clear(); IN.clear(); OUT.clear(); PEAK.update(n=0, cap=0)
    t0 = time.perf_counter(); X.step(); ts = time.perf_counter() - t0
    stepT = dict(T); stepN = dict(N); stepIN = dict(IN); stepOUT = dict(OUT); peak = dict(PEAK)
    T.clear(); N.clear()
    t0 = time.perf_counter(); c = X.vacuum_element(modes); tv = time.perf_counter() - t0
    if k % max(1, nsteps//4) == 0 or k == nsteps - 1:
        print(f"step {k+1} t={dt*(k+1):.3f} step {ts:.2f}s vac {tv:.3f}s (apply {T.get('_apply',0):.3f}) counts {X.counts} |C|={abs(c):.4f}")
        for nm in stepT:
            print(f"   {nm:20s} {stepT[nm]:8.3f}s calls {stepN[nm]:4d} in {stepIN[nm]:10d} out {stepOUT[nm]:10d}  ns/in {1e9*stepT[nm]/max(1,stepIN[nm]):.0f}")
        print("   python overhead", ts - sum(stepT.values()), "peak table n", peak["n"], "cap", peak["cap"], "stored", sum(len(o[0]) for o in X.ops))
