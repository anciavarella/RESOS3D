"""Measurements in the basis {1, c, c^dag, c^dag c} (Stage 5), for comparison with measure_dict.py.

    python scripts/measure_opbasis.py L_MAX N_R [options]

Options are --delta, --w-max, --dt, --steps, --channel, --cut, and --seconds. The parameters and the
normalization of the source are those of measure_dict.py. The results are appended to
data/stage5_error.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_dict import TIMES, setup  # noqa: E402
from rlm3d.exact2b import PairBasis  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.prop_opbasis import compile_step, propagate, width  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402
from rlm3d.trotter import trotter_terms  # noqa: E402


def main(args):
    item = dict(l_max=args.l_max, n_r=args.n_r, channel=args.channel, dt=args.dt, cut=args.cut,
                delta=args.delta, w_max=args.w_max)
    out = ResultsFile(ROOT/"data/stage5_error.csv", list(item))
    if out.has(item):
        return
    p, ch, source = setup(args.l_max, args.n_r, args.channel)
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    v = B.vector(source)
    ref = B.trotter_correlator(v, v, args.dt, args.steps)[:, 0]
    snaps, n = {}, p.n_modes

    def after(k, op, rec):
        if any(abs(k*args.dt - t) < 1e-9 for t in TIMES):
            w = [width(q, n) for q in op]
            snaps[k] = (len(op), rec.peak_rows, sum(x == 2 for x in w), max(w), rec.weight_delta)

    stop = ""
    try:
        c, rec = propagate(compile_step(trotter_terms(p, args.dt), n), source, n, args.steps,
                           delta=args.delta, w_max=args.w_max, cut=args.cut, max_rows=2000000,
                           max_seconds=args.seconds, after_step=after)
    except PropagationStopped as e:
        c, rec, stop = e.out, e.record, type(e).__name__
    for k, (rows, peak, pairs, widest, wd) in snaps.items():
        err = np.abs(c[:k + 1, 0] - ref[:k + 1])
        out.append(item | dict(
            t=round(k*args.dt, 6), rows=rows, peak_rows=peak, pair_rows=pairs, widest=widest,
            weight_delta=f"{wd:.3e}", err=f"{err[-1]:.3e}", max_err=f"{err.max():.3e}",
            c_re=round(c[k, 0].real, 8), c_im=round(c[k, 0].imag, 8), stopped=stop,
            wall_time=round(rec.wall_time, 1)))
    print(item, stop, f"{rec.wall_time:.1f} s, steps {len(c) - 1}, sector {B.dim}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("l_max", type=int)
    ap.add_argument("n_r", type=int)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--w-max", type=int)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--channel", choices=list(CHANNELS), default="3S1")
    ap.add_argument("--cut", choices=["factor", "term"], default="term")
    ap.add_argument("--seconds", type=float, default=60.0)
    main(ap.parse_args())
