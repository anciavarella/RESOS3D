"""Mean field propagation on the periodic cubic lattice (rlm3d/cubic.py).

    python scripts/measure_cubic.py rows L SOURCE [--rules NAME ...] [--deltas DELTA ...] [options]
    python scripts/measure_cubic.py separate L A [--weights W ...] [--fields F ...] [options]
    python scripts/measure_cubic.py operators L A [--ranks R ...] [--spread] [options]
    python scripts/measure_cubic.py sparse L A [--rank R] [--delta DELTA] [--spread] [options]
    python scripts/measure_cubic.py propagate L [--channel CH] [--dt DT ...] [--t-max T] [options]
    python scripts/measure_cubic.py phase L [--channel CH] [--eps EPS] [options]

rows      evolves the product of the operators c of the source with rlm3d/prop_mean_field.py. SOURCE is 1S0, 3S1, or the number of nucleons (point_nucleons
          in cubic.py). The names of the rules are those of measure_mean_field.py and k3 and k5 for three nucleons. The operator O is at the origin, and the correlators with the operator
          at the origin and with that of total momentum zero (multiplied by L^(3/2), which gives C(0) = 1) are compared with the exact evolution of the state with the
          same Trotter circuit. Rows are appended to data/explore_cubic_rows.csv.
separate  evolves every operator c(t) separately with a cutoff of the weight 2 R - 1 with rlm3d/separate_field.py and appends the largest times with an error of the
          correlator below 0.01 and 0.05 to data/explore_cubic_separate.csv.
operators the same as separate for the operator at the origin with rlm3d/separate_cubic.py, which does not use the state of A nucleons, up to weight 3 (rank 2). r05 is the largest time with an error below 0.05 |C(t)|. The exact
          evolution of the state is the reference if it has at most --max-states amplitudes. Rows are appended to data/explore_cubic_operators.csv. With --spread the nucleons (A <= 4)
          are at different sites of a cube with the distance sqrt(2) a.
sparse    the same as operators with rlm3d/separate_sparse.py for any rank (3 is weight 5) and the cutoff delta. The reference is the evolution of the state with the same Trotter circuit, so that the
          error contains the truncation and the cutoff. The run ends if the error is larger than 0.05 and 0.05 |C(t)|, or at the limits --seconds and --max-terms. The times t01, t05, and r05
          are interpolated linearly between the steps, and they are empty if they are not reached. Rows are appended to data/explore_cubic_sparse.csv. With --links hash or --links block the form of the
          group of links is given, and the rows are appended to data/explore_cubic_sparse_links.csv, which contains the form in an additional column. The default is hash.
propagate evolves the pair with total momentum zero with rlm3d/prop_cubic.py, saves the correlator in data/explore_cubic_corr_*.npz, and appends p cot(delta) from it and
          from the exact correlator for the same T to data/explore_cubic_propagated.csv. With two values of --dt the extrapolation in dt^2 is added (dt = 0).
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
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_mean_field import RULES as RULES_2  # noqa: E402
from measure_separate_field import window  # noqa: E402
from rlm3d.cubic import (hamiltonian_terms, inverse_amplitude, lattice_params, pair_correlator, pair_source, pair_spectrum, point_nucleons,  # noqa: E402
                         product_source, quantum_number_codes, trotter_step, trotter_terms)
from rlm3d.estimator import fourier, p_cot_delta_complex  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.prop_cubic import CubicPropagation  # noqa: E402
from rlm3d.prop_dict import compile_step  # noqa: E402
from rlm3d.prop_mean_field import propagate  # noqa: E402
from rlm3d.prop_numba import NucleonBasis  # noqa: E402
from rlm3d.prop_numba import propagate as propagate_state  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402
from rlm3d.separate_cubic import correlator  # noqa: E402
from rlm3d.separate_sparse import SparseOperators  # noqa: E402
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


def nucleons_of(args):
    """The nucleons of the options A and --spread."""
    if not args.spread:
        return point_nucleons(args.A)
    if args.A > 4:
        raise ValueError("the option --spread requires A <= 4")
    return [(x, s) for x, (_, s) in zip([(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)], point_nucleons(args.A))]


def crossing(t, err, limit):
    """The time at which err exceeds limit for the first time, interpolated linearly, or an empty string."""
    i = np.flatnonzero(err > limit)
    if len(i) == 0:
        return ""
    k = i[0]
    return round(float(t[k - 1] + (t[k] - t[k - 1])*(limit - err[k - 1])/(err[k] - err[k - 1])), 5)


def sparse(args):
    p, base = parameters(args)
    form = {} if args.links is None else dict(links=args.links)
    out = ResultsFile(ROOT/f"data/explore_cubic_sparse{'_links' if form else ''}.csv", ["a", "L", "scale", "A", "source", "rank", "field", "dt", "delta", "floor", *form])
    item = base | dict(A=args.A, source="spread" if args.spread else "point", rank=args.rank, field=args.field, dt=args.dt, delta=args.delta, floor=args.floor) | form
    if out.has(item):
        return
    source = product_source(p, nucleons_of(args), False)
    (modes, x0), = source.items()
    n = round(args.t_max/args.dt)
    B = NucleonBasis(p, modes, codes=quantum_number_codes(p))
    ref = propagate_state(B.compile(trotter_terms(p, args.dt)), B.vector(source), n)[0][:, 0]
    X, c, stop, start = SparseOperators(p, modes[::-1], args.dt, args.rank, args.field, args.delta, args.floor, args.max_terms, **form), [1.0], "", time.time()
    for k in range(1, n + 1):
        try:
            X.step()
        except PropagationStopped as e:
            stop = type(e).__name__
            break
        c.append(x0**2*X.vacuum_element(modes))
        err = abs(c[-1] - ref[k])
        if args.verbose:
            print(k*args.dt, f"|C|={abs(ref[k]):.4f} error={err:.4f}", X.counts[-1], f"{time.time() - start:.0f} s", flush=True)
        if err > max(0.05, 0.05*abs(ref[k])):
            break
        if time.time() - start > args.seconds:
            stop = "seconds"
            break
    c = np.array(c)
    t, err = args.dt*np.arange(len(c)), np.abs(c - ref[:len(c)])
    row = item | dict(n_modes=p.n_modes, states=B.dim, pair_energy=round(CHANNELS["3S1"].coupling(p)/p.a**3, 2), t_end=round(float(t[-1]), 6), t01=crossing(t, err, 0.01),
                      t05=crossing(t, err, 0.05), r05=crossing(t, err/np.abs(ref[:len(c)]), 0.05), c_end=f"{abs(ref[len(c) - 1]):.4f}", err_end=f"{err[-1]:.4f}",
                      counts="+".join(str(x) for x in X.counts[-1]), stopped=stop, seconds=round(time.time() - start, 1), err=" ".join(f"{x:.2e}" for x in err))
    out.append(row)
    print(*(f"{k}={x}" for k, x in row.items() if k != "err"), flush=True)


def operators(args):
    p, base = parameters(args)
    out = ResultsFile(ROOT/"data/explore_cubic_operators.csv", ["a", "L", "scale", "A", "source", "rank", "field", "dt", "T"])
    base |= dict(A=args.A, source="spread" if args.spread else "point")
    items = [base | dict(rank=r, field=f, dt=args.dt, T=args.t_max) for r in args.ranks for f in args.fields]
    items = [x for x in items if not out.has(x)]
    if not items:
        return
    source = product_source(p, nucleons_of(args), False)
    n, ref, states = round(args.t_max/args.dt), None, ""
    t = args.dt*np.arange(n + 1)
    try:
        B = NucleonBasis(p, next(iter(source)), max_states=args.max_states, codes=quantum_number_codes(p))
        if B.dim <= args.max_states:
            v, states = B.vector(source), B.dim
            ref = expm_multiply(-1j*B.hamiltonian(hamiltonian_terms(p)), v.astype(complex), start=0, stop=t[-1], num=n + 1) @ v
    except (PropagationStopped, ValueError):        # the state is too large
        pass
    for item in items:
        start = time.time()
        c = correlator(p, source, source, args.dt, n, rank=item["rank"], field=item["field"])
        row = item | dict(n_modes=p.n_modes, states=states, pair_energy=round(CHANNELS["3S1"].coupling(p)/p.a**3, 2))
        for tol in (0.01, 0.05):
            row[f"t{100*tol:02.0f}"] = "" if ref is None else round(float(window(t, ~(np.abs(c - ref) < tol))), 5)
        row["r05"] = "" if ref is None else round(float(window(t, ~(np.abs(c - ref) < 0.05*np.abs(ref)))), 5)        # relative to |C(t)|
        row |= dict(c_end="" if ref is None else f"{abs(ref[-1]):.4f}", seconds=round(time.time() - start, 1),
                    c_re=" ".join(f"{x:.5f}" for x in c.real), c_im=" ".join(f"{x:.5f}" for x in c.imag))
        out.append(row)
        print(*(f"{k}={x}" for k, x in row.items() if k not in ("c_re", "c_im")), flush=True)


def propagated(args):
    p, base = parameters(args)
    source, results = pair_source(p, args.channel), {}
    for dt in args.dt:
        path = ROOT/f"data/explore_cubic_corr_{args.channel}_a{p.a:g}_L{p.L}_s{args.scale:g}_dt{dt:g}_T{args.t_max:g}_del{args.delta:g}.npz"
        if not path.exists():
            c, rec = CubicPropagation(p, dt).propagate(source, round(args.t_max/dt), delta=args.delta, max_seconds=args.seconds)
            save_new(path, corr=c, dt=dt, rows=rec.final_rows, seconds=rec.wall_time)
        with np.load(path) as f:
            results[dt] = f["corr"], int(f["rows"]), float(f["seconds"])
    out = ResultsFile(ROOT/"data/explore_cubic_propagated.csv", ["a", "L", "scale", "channel", "eps", "T", "delta", "dt", "E"])

    def p_cot(c, dt):
        G = fourier(dt*np.arange(len(c)), c, args.energies, args.eps)
        return p_cot_delta_complex(inverse_amplitude(p, args.channel, G), np.array(args.energies), args.eps)

    items = {}
    for dt, (c, rows, seconds) in results.items():
        exact_c = pair_correlator(p, args.channel, dt*np.arange(len(c)))
        items[dt] = p_cot(c, dt), p_cot(exact_c, dt), f"{np.abs(c - exact_c).max():.2e}", rows, round(seconds, 1)
    if len(results) == 2:
        h, k = sorted(results)
        m = round(k/h)
        c = (m**2*results[h][0][::m] - results[k][0])/(m**2 - 1)
        exact_c = pair_correlator(p, args.channel, k*np.arange(len(c)))
        items[0.0] = p_cot(c, k), p_cot(exact_c, k), f"{np.abs(c - exact_c).max():.2e}", "", ""
    for dt, (y, ref, err, rows, seconds) in items.items():
        for E, u, v in zip(args.energies, y, ref):
            row = base | dict(channel=args.channel, eps=args.eps, T=args.t_max, delta=args.delta, dt=dt, E=E, n_modes=p.n_modes, rows=rows, err_corr=err,
                              p_cot=f"{u.real:.6f}", p_cot_exact=f"{v.real:.6f}", seconds=seconds)
            if not out.has(row):
                out.append(row)
            print(f"dt={dt:g} E={E:g} p cot(delta)={u.real:.5f} exact={v.real:.5f} error of C={err} rows={rows} {seconds} s", flush=True)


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
    for name in ("rows", "separate", "operators", "sparse", "propagate", "phase"):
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
        elif name == "operators":
            s.add_argument("A", type=int)
            s.add_argument("--ranks", type=int, nargs="+", default=[1, 2])
            s.add_argument("--fields", nargs="+", choices=["vacuum", "separate"], default=["separate"])
            s.add_argument("--dt", type=float, default=0.0025)
            s.add_argument("--t-max", type=float, default=0.15)
            s.add_argument("--spread", action="store_true")
            s.add_argument("--max-states", type=int, default=1000000)
        elif name == "sparse":
            s.add_argument("A", type=int)
            s.add_argument("--rank", type=int, default=3)
            s.add_argument("--field", choices=["vacuum", "separate"], default="separate")
            s.add_argument("--dt", type=float, default=0.005)
            s.add_argument("--t-max", type=float, default=0.3)
            s.add_argument("--delta", type=float, default=1e-5)
            s.add_argument("--floor", type=float, default=0.1, help="limit of the contributions within a step in units of delta")
            s.add_argument("--spread", action="store_true")
            s.add_argument("--seconds", type=float, default=1200.0)
            s.add_argument("--max-terms", type=int, default=3000000)
            s.add_argument("--links", choices=["hash", "block"], help="form of the group of links, see above")
            s.add_argument("--verbose", action="store_true")
        else:
            if name == "propagate":
                s.add_argument("--dt", type=float, nargs="+", default=[0.01, 0.005], help="the larger step has to be a multiple of the smaller one")
                s.add_argument("--t-max", type=float, default=1.5)
                s.add_argument("--delta", type=float, default=1e-6)
                s.add_argument("--seconds", type=float, default=1500.0)
            s.add_argument("--channel", choices=["1S0", "3S1"], default="3S1")
            s.add_argument("--eps", type=float, default=4.0)
            s.add_argument("--energies", type=float, nargs="+", default=[1.0, 2.0, 5.0, 10.0])
    args = ap.parse_args()
    dict(rows=rows, separate=separate, operators=operators, sparse=sparse, propagate=propagated, phase=phase)[args.part](args)
