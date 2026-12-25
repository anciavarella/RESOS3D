"""Replacement of removed Majorana monomials by a mean field for the operator of three nucleons at one point.

    python scripts/measure_mean_field_triton.py N_R [--l-max L] [--couplings fixed|tuned] [--dt DT ...] [--t-max T] [--rules NAME ...] [--seconds S]

The product c c c is evolved as one operator with rlm3d/prop_mean_field.py, and the correlator is compared with the exact Trotter evolution with the same dt.
The couplings are those of scripts/measure_triton.py: fixed is the setting of the part majorana (l_max = 0 only), and tuned is that of the
part engine. Rows are appended to data/explore_mean_field_triton.csv, and items that are in the file are skipped.

err_max      largest error of the correlator, which is 1 at t = 0
steps        number of steps that were completed within the limit of the time (seconds) for each run
states       number of states of three nucleons with the quantum numbers of the source
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_triton import tuned  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.prop_dict import compile_step  # noqa: E402
from rlm3d.prop_mean_field import propagate  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.triton_propagation import TritonPropagation, three_body_terms  # noqa: E402
from rlm3d.trotter import Step, make_factor, two_body_groups  # noqa: E402

RULES = {"delete 1e-4": dict(delta=1e-4), "mean 1e-4": dict(delta=1e-4, replace="mean"),
         "k_max=3 delete": dict(k_max=3), "k_max=3 mean": dict(k_max=3, replace="mean"),
         "k_max=5 delete": dict(k_max=5), "k_max=5 mean": dict(k_max=5, replace="mean"),
         "paired+mean 1e-5": dict(delta=1e-5, replace="mean", local="paired"), "all 1e-5": dict(delta=1e-5, local="all")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("n_r", type=int)
    ap.add_argument("--l-max", type=int, default=0)
    ap.add_argument("--couplings", choices=["fixed", "tuned"], default="fixed")
    ap.add_argument("--dt", type=float, nargs="+", default=[0.005])
    ap.add_argument("--t-max", type=float, default=0.2)
    ap.add_argument("--rules", nargs="+", choices=list(RULES), default=list(RULES))
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()
    if args.couplings == "tuned":
        p, _, P, _ = tuned(2.0, args.n_r, args.l_max, 4.0)
    elif args.l_max:
        ap.error("the fixed couplings are defined for l_max = 0")
    else:
        p = Params(a=2.0, n_r=args.n_r, l_max=0, omega=4.0, c_s=0, c_t=0, n_nucleons=3)
        P = TritonPropagation(p, (np.full((1, p.n_r), -900.0), np.full((1, p.n_r), -600.0)), np.full(p.n_r, 3000.0))
    v = P.source()
    O = {tuple(s): x for s, x in zip(P.basis.states.tolist(), v) if x}
    h, d3 = [[t] for t in P.one_body] + two_body_groups(P.two_body), three_body_terms(p, P.d_3)
    out = ResultsFile(ROOT/"data/explore_mean_field_triton.csv", ["n_r", "l_max", "couplings", "dt", "T", "rule"])
    for dt in args.dt:
        n = round(args.t_max/dt)
        compiled = compile_step(Step([(make_factor(f), tau) for f, tau in [(f, dt/2) for f in h] + [(d3, dt)] + [(f, dt/2) for f in h[::-1]]]))
        ref, _ = P.propagate(P.compile(dt), v, n)
        for name in args.rules:
            item = dict(n_r=args.n_r, l_max=args.l_max, couplings=args.couplings, dt=dt, T=args.t_max, rule=name)
            if out.has(item):
                continue
            stop = ""
            try:
                got, rec = propagate(compiled, O, p.n_modes, n, max_rows=3_000_000, max_seconds=args.seconds, **RULES[name])
            except PropagationStopped as e:
                got, rec, stop = e.out, e.record, type(e).__name__
            err = np.abs(got[:, 0] - ref[:len(got)]).max()
            row = item | dict(n_modes=p.n_modes, states=P.basis.dim, steps=len(got) - 1, err_max=f"{err:.2e}", rows=rec.final_rows, peak_rows=rec.peak_rows,
                              stopped=stop, run_time=round(rec.wall_time, 1))
            out.append(row)
            print(*row.values(), flush=True)
