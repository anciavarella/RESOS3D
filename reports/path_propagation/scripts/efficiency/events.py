import sys, time
import numpy as np
from common import setup
from rlm3d.trotter import trotter_step
from rlm3d import prop_dict
import fastmaj
l_max, n_r, delta, steps = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
p, ch, source = setup(l_max, n_r)
f = prop_dict.compile_step(trotter_step(p, 0.005))
fastmaj.propagate(f, source, p.n_modes, 1, delta=1e-2, prefilter=True)
for pre in (False, True):
    out, rows, op, times = fastmaj.propagate(f, source, p.n_modes, steps, delta=delta, cut="rotation", prefilter=pre, readout_every=1000)
    st = op.stats
    print(f"l_max {l_max} n_r {n_r} delta {delta} steps {steps} prefilter {pre}: rows {rows[-1]} kernel {times[-1]:.2f}s visits {st[0]:.3e} anti {st[1]:.3e} pair updates {st[12]:.3e} "
          f"appended {st[2]:.3e} cut at birth {st[13]:.3e} removed total {st[3]:.3e} | ns/visit {times[-1]/st[0]*1e9:.1f} ns/anti {times[-1]/st[1]*1e9:.1f}")
