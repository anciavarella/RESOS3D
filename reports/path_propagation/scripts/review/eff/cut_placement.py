"""Error of the Majorana propagation against the position of the cutoff: rotation, factor, or Trotter step (prototype engine).

With cut=step no row is removed inside a step, so the number of rows inside a step is not bounded. The test is run at sizes for which
all monomials can be stored, and it measures the accuracy at an equal number of rows after the cutoff.
"""
import sys, time
import numpy as np
from common import setup
from rlm3d.trotter import trotter_step
from rlm3d.exact2b import PairBasis
from rlm3d import prop_dict
from rlm3d.prop_dict import initial_operator, Readout
import fastmaj

def run(l_max, n_r, delta, dt, T, cut):
    p, ch, source = setup(l_max, n_r)
    f = prop_dict.compile_step(trotter_step(p, dt))
    n = round(T/dt)
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z)); v = B.vector(source)
    ref = B.trotter_correlator(v, v, dt, n)[:, 0]
    C = fastmaj.Compiled(f, p.n_modes)
    op = fastmaj.Operator(initial_operator(source), C.W)
    read = Readout(source, p.n_modes)
    out = [read(op.to_dict())]; rows = []; peak = 0
    t0 = time.perf_counter()
    for k in range(n):
        op.ensure(8)
        if cut.startswith("two"):
            ratio = float(cut.split(":")[1])
            op.step(C, delta/ratio, 0, True)
            peak = max(peak, int(op.stats[6]))
            op.stats[7] = fastmaj.truncate_all(op.coef, op.alive, op.n, delta, op.stats)
            op.stats[6] = op.stats[7]
        elif cut == "step":
            op.step(C, 0.0, 0, True)
            peak = max(peak, op.rows)
            op.stats[7] = fastmaj.truncate_all(op.coef, op.alive, op.n, delta, op.stats)
        else:
            op.step(C, delta, 0 if cut == "rotation" else 1, True)
            peak = max(peak, int(op.stats[6]))
            if k == 0 and cut == "rotation":
                op.stats[7] = fastmaj.truncate_all(op.coef, op.alive, op.n, delta, op.stats)
        out.append(read(op.to_dict())); rows.append(op.rows)
        if time.perf_counter() - t0 > MAXS:
            break
    n = len(out) - 1
    err = np.abs(np.array(out) - ref[:n + 1])
    print(f"l_max {l_max} n_r {n_r} dt {dt} delta {delta:g} cut {cut:10s}: max_err(t={n*dt:.3f}) {err.max():.3e} err(t=0.1) {err[:round(0.1/dt)+1].max():.3e} rows end {rows[-1]} mean rows {np.mean(rows):.0f} peak inside {peak} weight {op.stats[5]:.2e} time {time.perf_counter()-t0:.1f}s", flush=True)

MAXS = float(sys.argv[7]) if len(sys.argv) > 7 else 1e9
l_max, n_r, T = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
for dt in [float(x) for x in sys.argv[4].split(",")]:
    for delta in [float(x) for x in sys.argv[5].split(",")]:
        for cut in sys.argv[6].split(","):
            run(l_max, n_r, delta, dt, T, cut)
