"""Throughput of the prototype and error against the exact Trotter reference. Output: one csv line per step to stdout/file."""
import sys, time, argparse
import numpy as np
from common import setup
from rlm3d.trotter import trotter_step
from rlm3d.exact2b import PairBasis
from rlm3d import prop_dict
import fastmaj

ap = argparse.ArgumentParser()
ap.add_argument("l_max", type=int); ap.add_argument("n_r", type=int)
ap.add_argument("--delta", type=float, default=1e-4); ap.add_argument("--dt", type=float, default=0.005)
ap.add_argument("--steps", type=int, default=20); ap.add_argument("--cut", default="rotation")
ap.add_argument("--prefilter", type=int, default=1); ap.add_argument("--seconds", type=float, default=300)
ap.add_argument("--max-rows", type=float, default=2e7); ap.add_argument("--out", default=None)
args = ap.parse_args()
p, ch, source = setup(args.l_max, args.n_r)
f = prop_dict.compile_step(trotter_step(p, args.dt))
# warm up the kernel
fastmaj.propagate(f, source, p.n_modes, 1, delta=1e-2, cut=args.cut, prefilter=bool(args.prefilter))
out, rows, op, times = fastmaj.propagate(f, source, p.n_modes, args.steps, delta=args.delta, cut=args.cut, prefilter=bool(args.prefilter),
                                         max_seconds=args.seconds, max_rows=args.max_rows, verbose=True)
B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
v = B.vector(source)
ref = B.trotter_correlator(v, v, args.dt, len(out) - 1)[:, 0]
err = np.abs(out - ref)
st = op.stats
print(f"RESULT l_max {args.l_max} n_r {args.n_r} delta {args.delta} dt {args.dt} cut {args.cut} prefilter {args.prefilter} steps {len(out)-1} "
      f"t {args.dt*(len(out)-1):.4f} rows {rows[-1]} peak {int(st[6])} max_err {err.max():.3e} last_err {err[-1]:.3e} kernel_time {times[-1]:.2f}s "
      f"visits {st[0]:.3e} anti {st[1]:.3e} lookups {st[9]:.3e} cand {st[8]:.3e} visits/s {st[0]/times[-1]:.3e} W {op.W}")
if args.out:
    with open(args.out, "a") as fh:
        for k in range(1, len(out)):
            fh.write(f"{args.l_max},{args.n_r},{args.delta},{args.dt},{args.cut},{args.prefilter},{k},{k*args.dt:.4f},{rows[k]},{err[:k+1].max():.3e},{times[k-1]:.3f}\n")
