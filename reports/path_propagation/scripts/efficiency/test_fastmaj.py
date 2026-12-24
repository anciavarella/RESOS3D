import sys, time
import numpy as np
from common import setup
from rlm3d.trotter import trotter_step
from rlm3d import prop_dict
import fastmaj

def check(l_max, n_r, delta, steps, cut):
    p, ch, source = setup(l_max, n_r)
    f = prop_dict.compile_step(trotter_step(p, 0.005))
    t0 = time.perf_counter()
    ref, rec = prop_dict.propagate(f, source, p.n_modes, steps, delta=delta, cut=cut)
    t1 = time.perf_counter()
    for pre in (False, True):
        ta = time.perf_counter()
        out, rows, op, times = fastmaj.propagate(f, source, p.n_modes, steps, delta=delta, cut=cut, prefilter=pre)
        tb = time.perf_counter()
        print(f"l{l_max} Nr{n_r} delta {delta} cut {cut} prefilter {pre}: max diff {np.abs(out-ref[:,0]).max():.2e} rows {rows[-1]} vs {rec.final_rows}"
              f" peak {int(op.stats[6])} vs {rec.peak_rows} removed {int(op.stats[3])} vs {rec.n_delta} weight {op.stats[5]:.6e} vs {rec.weight_delta:.6e}"
              f" | dict {t1-t0:.2f}s fast {tb-ta:.2f}s (incl. jit+readout) visits {op.stats[0]:.3e}")

check(0, 2, 0.0, 20, "rotation")
check(0, 2, 1e-4, 40, "rotation")
check(0, 2, 1e-4, 40, "factor")
check(0, 3, 1e-4, 30, "rotation")
check(1, 1, 1e-4, 4, "rotation")
check(1, 1, 1e-3, 1, "factor")
check(1, 5, 1e-4, 1, "rotation")
