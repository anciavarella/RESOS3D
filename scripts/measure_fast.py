"""Measurements with the fast engine (Stage 4).

    python scripts/measure_fast.py error L_MAX N_R [options]   error against delta, two nucleons
    python scripts/measure_fast.py speed A L_MAX N_R           size, memory, and time per step

Options are --delta (several values), --dt, --steps, and --channel. All runs use a = 2 fm,
omega = 4 MeV, and the tuned couplings. The parameters and the normalization of the source are those
of measure_dict.py. The couplings are tuned for two nucleons and are used without a three-body term
for A > 2, so these runs measure the cost only. The results are appended to data/stage4_error.csv
and data/stage4_speed.csv.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_dict import setup  # noqa: E402
from rlm3d.exact2b import PairBasis  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.prop_numba import NucleonBasis, propagate  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402


def measure_error(args):
    """Largest error of the correlator against the exact Trotter evolution."""
    out = ResultsFile(ROOT/"data/stage4_error.csv", ["l_max", "n_r", "channel", "dt", "steps", "delta"])
    p, ch, source = setup(args.l_max, args.n_r, args.channel)
    N = NucleonBasis(p, next(iter(source)))
    start = time.perf_counter()
    c = N.step(args.dt)
    t_compile = time.perf_counter() - start
    v = N.vector(source)
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    w = B.vector(source)
    ref = B.trotter_correlator(w, w, args.dt, args.steps)[:, 0]
    propagate(c, v, 1)      # compilation of the kernel
    for delta in args.delta:
        row = dict(l_max=args.l_max, n_r=args.n_r, channel=args.channel, dt=args.dt, steps=args.steps,
                   delta=delta)
        if out.has(row):
            continue
        x, rec = propagate(c, v, args.steps, delta=delta)
        row |= dict(states=N.dim, peak_rows=rec.peak_rows, final_rows=rec.final_rows,
                    max_err=f"{np.abs(x[:, 0] - ref).max():.3e}", weight_delta=f"{rec.weight_delta:.3e}",
                    compile_time=round(t_compile, 2), wall_time=round(rec.wall_time, 3))
        out.append(row)
        print(row, flush=True)


def measure_speed(args):
    out = ResultsFile(ROOT/"data/stage4_speed.csv", ["A", "l_max", "n_r"])
    row = dict(A=args.A, l_max=args.l_max, n_r=args.n_r)
    if out.has(row):
        return
    p = replace(setup(args.l_max, args.n_r, "3S1")[0], n_nucleons=args.A)
    clock = [time.perf_counter()]
    N = NucleonBasis(p, range(args.A))
    clock.append(time.perf_counter())
    c = N.step(args.dt)
    clock.append(time.perf_counter())
    d = p.modes_per_radius
    v = N.vector({tuple(range(n*d, n*d + args.A)): 1/np.sqrt(p.n_r) for n in range(p.n_r)})
    propagate(c, v, 1)
    norm = []
    _, rec = propagate(c, v, args.steps, max_seconds=20,
                       after_step=lambda k, y, r: norm.append(np.linalg.norm(y)))
    row |= dict(n_modes=p.n_modes, states=N.dim, reached=rec.peak_rows, blocks=len(c.kind),
                rotations=c.rotations, memory_mb=round((c.memory + N.states.nbytes + N.keys.nbytes)/1e6, 1),
                basis_time=round(clock[1] - clock[0], 2), compile_time=round(clock[2] - clock[1], 2),
                step_time=f"{rec.wall_time/len(norm):.4g}",
                rotations_per_second=f"{c.rotations*len(norm)/rec.wall_time:.3g}",
                norm_error=f"{abs(norm[-1] - 1):.1e}")
    out.append(row)
    print(row, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["error", "speed"])
    ap.add_argument("sizes", type=int, nargs="+", help="L_MAX N_R, or A L_MAX N_R for speed")
    ap.add_argument("--delta", type=float, nargs="+", default=[0.0])
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--channel", choices=list(CHANNELS), default="3S1")
    args = ap.parse_args()
    if len(args.sizes) != (2 if args.part == "error" else 3):
        ap.error("wrong number of sizes")
    *a, args.l_max, args.n_r = args.sizes
    args.A = a[0] if a else 2
    args.steps = args.steps or (200 if args.part == "error" else 3)
    (measure_error if args.part == "error" else measure_speed)(args)
