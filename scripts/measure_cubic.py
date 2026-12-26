"""Mean field propagation on the periodic cubic lattice (rlm3d/cubic.py).

    python scripts/measure_cubic.py rows L SOURCE [--rules NAME ...] [--deltas DELTA ...] [options]
    python scripts/measure_cubic.py separate L A [--weights W ...] [--fields F ...] [options]
    python scripts/measure_cubic.py phase L [--channel CH] [--eps EPS] [options]

rows      evolves the product of the operators c of the source with rlm3d/prop_mean_field.py. SOURCE is 1S0, 3S1, or the number of nucleons (point_nucleons
          in cubic.py). The names of the rules are those of measure_mean_field.py and k3 and k5 for three nucleons. The operator O is at the origin, and the correlators with the operator
          at the origin and with that of total momentum zero (multiplied by L^(3/2), which gives C(0) = 1) are compared with the exact evolution of the state with the
          same Trotter circuit. Rows are appended to data/explore_cubic_rows.csv.
separate  evolves every operator c(t) separately with a cutoff of the weight 2 R - 1 with rlm3d/separate_field.py and appends the largest times with an error of the
          correlator below 0.01 and 0.05 to data/explore_cubic_separate.csv.
phase     p cot(delta) of the exact pair on L^3 sites from the estimator for an infinite evolution time, appended to data/explore_cubic_phase.csv.

The couplings have the scattering lengths a_s = -23.7 fm (1S0) and 5.42 fm (3S1) on the infinite lattice. Common options are --a, --d3, and --scale (factor of
C_S and C_T). Items that are in the files are skipped. A run that exceeds --seconds or --max-rows is stored up to its last complete step.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_mean_field import RULES as RULES_2  # noqa: E402
from measure_separate_field import window  # noqa: E402
from rlm3d.cubic import (hamiltonian_terms, inverse_amplitude, lattice_params, pair_source, pair_spectrum, point_nucleons,  # noqa: E402
                         product_source, quantum_number_codes, trotter_step, trotter_terms)
from rlm3d.estimator import p_cot_delta_complex  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.prop_dict import compile_step  # noqa: E402
from rlm3d.prop_mean_field import propagate  # noqa: E402
from rlm3d.prop_numba import NucleonBasis  # noqa: E402
from rlm3d.prop_numba import propagate as propagate_state  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.separate_field import FIELDS, SparseSectors, evolve, exact  # noqa: E402

RULES = dict(RULES_2)
for _k in (3, 5):       # length caps for three nucleons, for which the length is odd
    RULES |= {f"k{_k}_delete": dict(k_max=_k, u_factor=True), f"k{_k}_mean": dict(k_max=_k, replace="mean", u_factor=True)}


def parameters(args):
    p = lattice_params(args.a, args.L, d_3=args.d3)
    p = replace(p, c_s=args.scale*p.c_s, c_t=args.scale*p.c_t)
    return p, dict(a=args.a, L=args.L, d_3=args.d3, scale=args.scale)


def rows(args):
    p, base = parameters(args)
    out = ResultsFile(ROOT/"data/explore_cubic_rows.csv", ["a", "L", "d_3", "scale", "source", "dt", "T", "rule", "delta"])
    base |= dict(source=args.source, dt=args.dt, T=args.t_max)
    items = [base | dict(rule=r, delta=d) for d in args.deltas for r in args.rules]
    items = [x for x in items if not out.has(x)]
    if not items:
        return
    if args.source.isdigit():
        source, sink = (product_source(p, point_nucleons(int(args.source)), q) for q in (False, True))
    else:
        source, sink = (pair_source(p, args.source, q) for q in (False, True))
    B, n = NucleonBasis(p, next(iter(source)), codes=quantum_number_codes(p)), round(args.t_max/args.dt)
    v = B.vector(source)
    state = {}
    ref, _ = propagate_state(B.compile(trotter_terms(p, args.dt)), v, n, sinks=np.array([v, B.vector(sink)]),
                             after_step=lambda k, y, rec: state.update(n=int((np.abs(y) > 1e-14).sum())))
    factors, norm = compile_step(trotter_step(p, args.dt)), np.array([1, p.L**1.5])
    for item in items:
        stop, mean = "", []
        try:
            c, rec = propagate(factors, source, p.n_modes, n, delta=item["delta"], sinks=[source, sink], max_rows=args.max_rows, max_seconds=args.seconds,
                               after_step=lambda k, op, rec: mean.append(op.rows), **RULES[item["rule"]])
        except PropagationStopped as e:
            c, rec, stop = e.out, e.record, type(e).__name__
        e = np.maximum.accumulate(np.abs(c - ref[:len(c)])*norm, axis=0)
        t = args.dt*np.arange(len(c))
        row = item | dict(n_modes=p.n_modes, states=state["n"], t_end=round(float(t[-1]), 6), err_point=f"{e[-1, 0]:.2e}", err_zero=f"{e[-1, 1]:.2e}",
                          t01=round(float(window(t, e[:, 1] > 0.01)), 6), c_point=f"{abs(ref[len(c) - 1, 0]):.4f}", c_zero=f"{abs(ref[len(c) - 1, 1])*norm[1]:.4f}",
                          mean_rows=round(float(np.mean(mean or [0])), 1), peak_rows=rec.peak_rows, stopped=stop, seconds=round(rec.wall_time, 1))
        out.append(row)
        print(*(f"{k}={x}" for k, x in row.items() if k not in base), flush=True)


def separate(args):
    p, base = parameters(args)
    out = ResultsFile(ROOT/"data/explore_cubic_separate.csv", ["a", "L", "d_3", "scale", "A", "weight", "field", "dt", "T"])
    items = [base | dict(A=args.A, weight=w, field=f, dt=args.dt, T=args.t_max) for w in args.weights for f in args.fields]
    items = [x for x in items if not out.has(x)]
    if not items:
        return
    modes = [p.mode(x, s) for x, s in point_nucleons(args.A)][::-1]
    n = round(args.t_max/args.dt)
    t = args.dt*np.arange(n + 1)
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, args.A)
    psi0 = evolve(S, modes, (1,)*args.A, 1, "vacuum", args.dt, 0)[0].real
    ref = exact(S, psi0, args.A, t)
    for item in items:
        start = time.time()
        c = evolve(S, modes, (1,)*args.A, (item["weight"] + 1)//2, item["field"], args.dt, n) @ psi0
        err = np.abs(c - ref)
        row = item | dict(n_modes=p.n_modes, states=S.dim[args.A]) | {
            f"t{100*tol:02.0f}": round(float(window(t, ~(err < tol))), 5) for tol in (0.01, 0.05)} | dict(
            c_end=f"{abs(ref[-1]):.4f}", err_end=f"{err[-1]:.2e}", seconds=round(time.time() - start, 1))
        out.append(row)
        print(*(f"{k}={x}" for k, x in row.items() if k not in base), flush=True)


def phase(args):
    p, base = parameters(args)
    out = ResultsFile(ROOT/"data/explore_cubic_phase.csv", ["a", "L", "scale", "channel", "eps", "E"])
    E_n, w = pair_spectrum(p, args.channel)
    for E in args.energies:
        item = base | dict(channel=args.channel, eps=args.eps, E=E)
        y = p_cot_delta_complex(inverse_amplitude(p, args.channel, np.sum(w/(E + 1j*args.eps - E_n))), E, args.eps)
        if not out.has(item):
            out.append(item | dict(p_cot=f"{y.real:.6f}", violation=f"{y.imag:.6f}"))
        print(f"E={E:g} MeV  p cot(delta)={y.real:.5f} fm^-1  imaginary part={y.imag:.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("rows", "separate", "phase"):
        s = sub.add_parser(name)
        s.add_argument("L", type=int)
        s.add_argument("--a", type=float, default=2.0)
        s.add_argument("--d3", type=float, default=0.0)
        s.add_argument("--scale", type=float, default=1.0)
        if name == "rows":
            s.add_argument("source")
            s.add_argument("--rules", nargs="+", choices=list(RULES), default=["k2_mean", "paired_mean"])
            s.add_argument("--deltas", type=float, nargs="+", default=[1e-4])
            s.add_argument("--dt", type=float, default=0.005)
            s.add_argument("--t-max", type=float, default=0.2)
            s.add_argument("--seconds", type=float, default=20.0, help="limit for one rule and one cutoff")
            s.add_argument("--max-rows", type=int, default=2000000)
        elif name == "separate":
            s.add_argument("A", type=int)
            s.add_argument("--weights", type=int, nargs="+", default=[1, 3])
            s.add_argument("--fields", nargs="+", choices=FIELDS, default=["vacuum", "state"])
            s.add_argument("--dt", type=float, default=0.005)
            s.add_argument("--t-max", type=float, default=0.15)
        else:
            s.add_argument("--channel", choices=["1S0", "3S1"], default="3S1")
            s.add_argument("--eps", type=float, default=4.0)
            s.add_argument("--energies", type=float, nargs="+", default=[1.0, 2.0, 5.0, 10.0])
    args = ap.parse_args()
    dict(rows=rows, separate=separate, phase=phase)[args.part](args)
