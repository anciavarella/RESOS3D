"""Density response of a model of helium-4 on the cubic lattice from the evolution of the probe with a mean field (rlm3d/probe_cubic.py and rlm3d/alpha_cubic.py).

    python scripts/measure_response.py run A_FM L --q QX QY QZ [--forms RANK:FIELD ...] [--dt DT] [--t-max T] [--width W]
    python scripts/measure_response.py approximate A_FM L --q QX QY QZ [--forms RANK:FIELD ...]
    python scripts/measure_response.py sampled A_FM L --q QX QY QZ [--samples N ...] [--batches B]
    python scripts/measure_response.py exact A_FM L --q QX QY QZ      prints the exact strengths
    python scripts/measure_response.py summary [--forms ...]

The potential is fitted to -28.3 MeV for the nucleus at L = 4 and to a pair with the binding energy 0.4 MeV. The momentum of the probe is 2 pi/(L a) (QX, QY, QZ). The correlators are saved in data/explore_response_*.npz, and the
errors are appended to data/explore_response.csv. Runs that are in the file are skipped.

--engine, --picture, and --dtype are the arguments of Probe for the rank 2 (the defaults are auto, i.e. numba for 27 or more sites, interaction, and complex128). If one of them is not the default, the names of the npz files contain them, and the rows
are appended to files with the additional name _options, which contain the three in additional columns.

form     rank and field of the probe: 1:none is the free evolution of the struck nucleon, 1:field the mean field alone, 2:none the exact evolution of two nucleons without the others, and 2:field both. cut is the exact correlator that is set to
         zero after T
T        last time of the correlator in the Fourier transform in MeV^-1
error    largest |S(w) - S_exact(w)| for the excitation energies w from 0 to 80 MeV, divided by the largest value of S_exact, for the average over epsilon. S_exact contains all times
c_error  largest error of C(t) up to T divided by C(0)

approximate   the density for the field and the expectation value are those of a state that is a product of functions of the distances of the pairs (jastrow_state in alpha_cubic.py), and the time T is chosen by stopping_time in
         probe_cubic.py without the exact result. The expectation value in the exact state is computed with the same evolution (state exact). Rows are appended to data/explore_response_approximate.csv, and the correlators are
         saved in data/explore_response_approximate_*.npz
sampled  the same as approximate for the rank 2 with the field, where the density and the expectation values are averages over sampled positions (rlm3d/sampled_cubic.py). The field uses the density from the largest number of samples.
         Each number of samples is repeated for independent batches, and the state product is the exact sum for the same evolution. Rows are appended to data/explore_response_sampled.csv, and the correlators are saved in
         data/explore_response_sampled_*.npz. noise is the largest |S(w) - S_product(w)| for the same T
estimate estimated error at this T, and error is the exact one. T_best and error_best are the time with the smallest exact error and this error. All errors are divided by the largest value of the exact response
t05      largest time for which the error of C(t) is below 0.05 C(0)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.alpha_cubic import Alpha, averaged_response, fit_potential, jastrow_state, radius  # noqa: E402
from rlm3d.cubic import CubicParams  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.probe_cubic import ENGINES, PICTURES, NucleusResponse, error_estimate, probe_operators, stopping_time  # noqa: E402
from rlm3d.sampled_cubic import SampledState  # noqa: E402

FILE = ROOT/"data/explore_response.csv"
W = np.arange(0, 80.1, 1.0)
TIMES = (0.1, 0.2, 0.3, 0.4, 0.6)
AVERAGES = (5, 10, 20)
DEFAULTS = dict(engine="auto", picture="interaction", dtype="complex128")


def nucleus(args):
    g = fit_potential(CubicParams(args.a, 4, 0.0, 0.0), workers=args.workers)
    X = Alpha(CubicParams(args.a, args.L, 0.0, 0.0), g, args.workers)
    E, f = X.ground_state()
    e, w = X.response(f, args.q)
    return X, E, f, e - E, w


def transform(t, c, T, eps):
    """S(w) from C(t) up to T with the trapezoidal rule."""
    use = t <= T + 1e-9
    t, c = t[use], c[use]
    w = np.full(len(t), t[1])
    w[[0, -1]] /= 2
    return np.array([-np.imag(-1j*np.sum(w*np.exp(1j*(x + 1j*eps)*t)*c))/np.pi for x in W])


def options(args):
    """The arguments of Probe that are not the defaults, the end of the names of the csv files, that of the npz files, and the columns for the csv files."""
    chosen = {k: getattr(args, k) for k in DEFAULTS if getattr(args, k) != DEFAULTS[k]}
    if not chosen:
        return {}, "", "", {}
    return chosen | dict(dtype=np.dtype(args.dtype)), "_options", "".join(f"_{x}" for x in chosen.values()), {k: getattr(args, k) for k in DEFAULTS}


def run(args):
    chosen, end, tag, columns = options(args)
    out = ResultsFile(FILE.with_name(f"explore_response{end}.csv"), ["a", "L", "q", "width", "dt", "form", "T", "eps", *columns])
    base = columns | dict(a=args.a, L=args.L, q="".join(map(str, args.q)), width=args.width, dt=args.dt)
    forms = [x for x in ["cut", *args.forms] if not out.has(base | dict(form=x, T=args.t_max, eps=AVERAGES[-1]))]
    if not forms:
        return
    X, E, f, e, w = nucleus(args)
    n = round(args.t_max/args.dt)
    t = args.dt*np.arange(n + 1)
    exact = np.exp(-1j*np.outer(t, e)) @ w
    R = NucleusResponse(X, f, args.q, args.width, options=chosen)
    momentum = 2*np.pi*np.linalg.norm(args.q)/(args.L*args.a)
    print(f"g = ({X.g[0]:.3f}, {X.g[1]:.3f}) MeV, E = {E:.2f} MeV, radius {radius(X.p, f):.2f} fm, q = {momentum:.2f} fm^-1, strength {w.sum():.3f}, mean energy {np.sum(e*w)/w.sum():.1f} MeV", flush=True)
    for form in forms:
        start = time.time()
        if form == "cut":
            c = exact
        else:
            rank, field = form.split(":")
            c = R.correlator(int(rank), field == "field", args.dt, n)
        name = ROOT/f"data/explore_response_a{args.a:g}_L{args.L}_q{base['q']}_w{args.width:g}_dt{args.dt:g}_{form.replace(':', '')}{tag}.npz"
        if not name.exists():
            save_new(name, t=t, corr=c, exact=exact, energies=e, weights=w, g=np.array(X.g), E=E)
        err = np.abs(c - exact)/w.sum()
        late = np.flatnonzero(err > 0.05)
        t05 = round(float(t[late[0] - 1]), 4) if len(late) else ""
        text = []
        for T in [x for x in TIMES if x < args.t_max - 1e-9] + [args.t_max]:
            for eps in AVERAGES:
                S = averaged_response(e, w, W, eps)
                x = np.abs(transform(t, c, T, eps) - S).max()/S.max()
                text.append(f"{x:.3f}")
                out.append(base | dict(form=form, T=T, eps=eps, momentum=round(momentum, 4), E=round(E, 3), error=f"{x:.4f}", c_error=f"{err[t <= T + 1e-9].max():.4f}", t05=t05, seconds=round(time.time() - start, 1)))
        k = len(AVERAGES)
        print(form, "t05", t05, "error for each T (epsilon = 5, 10, 20)", " | ".join(" ".join(text[i:i + k]) for i in range(0, len(text), k)), f"{time.time() - start:.0f} s", flush=True)


def approximate(args):
    chosen, end, tag, columns = options(args)
    out = ResultsFile(ROOT/f"data/explore_response_approximate{end}.csv", ["a", "L", "q", "width", "dt", "form", "state", "eps", *columns])
    base = columns | dict(a=args.a, L=args.L, q="".join(map(str, args.q)), width=args.width, dt=args.dt)
    forms = [x for x in args.forms if not out.has(base | dict(form=x, state="exact", eps=AVERAGES[-1]))]
    if not forms:
        return
    X, E, f, e, w = nucleus(args)
    E_J, g, _, _ = jastrow_state(X)
    n = round(args.t_max/args.dt)
    t = args.dt*np.arange(n + 1)
    R = NucleusResponse(X, g, args.q, args.width, others=dict(true=f), two=any(x[0] == "2" for x in forms), options=chosen)
    print(f"E = {E:.2f} MeV, product state {E_J:.2f} MeV with the overlap {np.sum(f*g):.4f}", flush=True)
    for form in forms:
        start, (rank, field) = time.time(), form.split(":")
        C = R.correlators(int(rank), field == "field", args.dt, n)
        name = ROOT/f"data/explore_response_approximate_a{args.a:g}_L{args.L}_q{base['q']}_w{args.width:g}_dt{args.dt:g}_{form.replace(':', '')}{tag}.npz"
        if not name.exists():
            save_new(name, t=t, product=C["exact"], true=C["true"], energies=e, weights=w)
        for state, c in (("product", C["exact"]), ("exact", C["true"])):
            estimate = error_estimate(t, c[:, 0], c[:, 1])
            for eps in AVERAGES:
                S = averaged_response(e, w, W, eps)
                T, total = stopping_time(t, c[:, 0], estimate, W, eps)
                error = np.array([np.abs(transform(t, c[:, 0], x, eps) - S).max() for x in t[1:]])/S.max()
                k = round(T/args.dt)
                row = base | dict(form=form, state=state, eps=eps, E=round(E, 3), E_state=round(E_J if state == "product" else E, 3), strength=f"{c[0, 0].real/w.sum():.4f}", T=round(T, 4), estimate=f"{total[k]/S.max():.4f}",
                                  error=f"{error[k - 1]:.4f}", T_best=round(float(t[1 + np.argmin(error)]), 4), error_best=f"{error.min():.4f}", seconds=round(time.time() - start, 1))
                out.append(row)
                print(form, state, *(f"{x}={row[x]}" for x in ("eps", "strength", "T", "estimate", "error", "T_best", "error_best")), flush=True)


def sampled(args):
    chosen, end, tag, columns = options(args)
    out = ResultsFile(ROOT/f"data/explore_response_sampled{end}.csv", ["a", "L", "q", "width", "dt", "samples", "batch", "eps", *columns])
    base = columns | dict(a=args.a, L=args.L, q="".join(map(str, args.q)), width=args.width, dt=args.dt)
    name = ROOT/f"data/explore_response_sampled_a{args.a:g}_L{args.L}_q{base['q']}_w{args.width:g}_dt{args.dt:g}{tag}.npz"
    if name.exists():
        return
    X, E, f, e, w = nucleus(args)
    g = jastrow_state(X)[1]
    n, start = round(args.t_max/args.dt), time.time()
    t = args.dt*np.arange(n + 1)
    R = NucleusResponse(X, g, args.q, args.width, options=chosen)
    _, right, J = probe_operators(X.p, args.q, R.h)
    state, exact_density = SampledState(X.p, X.pair_function, width=args.width), R.rho
    for i, N in enumerate(sorted(args.samples)):
        for b in range(args.batches if N < max(args.samples) else 1):
            positions, rate = state.sample(N, 1000*i + b + 1)
            R.values[f"{N}_{b}"] = state.expectations(positions, np.diag(right), J)
    R.rho = state.density(positions)
    print(f"accepted moves {rate:.2f}, largest error of the density {np.abs(R.rho - exact_density).max():.1e} of {exact_density.max():.3f}, {time.time() - start:.0f} s", flush=True)
    C = R.correlators(2, True, args.dt, n)
    save_new(name, t=t, energies=e, weights=w, **C)
    for key, c in C.items():
        N, b = key.split("_") if key != "exact" else ("product", 0)
        estimate = error_estimate(t, c[:, 0], c[:, 1])
        for eps in AVERAGES:
            S = averaged_response(e, w, W, eps)
            T, total = stopping_time(t, c[:, 0], estimate, W, eps)
            x = transform(t, c[:, 0], T, eps)
            row = base | dict(samples=N, batch=b, eps=eps, strength=f"{c[0, 0].real/w.sum():.4f}", T=round(T, 4), estimate=f"{total[round(T/args.dt)]/S.max():.4f}", error=f"{np.abs(x - S).max()/S.max():.4f}",
                              noise=f"{np.abs(x - transform(t, C['exact'][:, 0], T, eps)).max()/S.max():.4f}", seconds=round(time.time() - start))
            out.append(row)
            print(*(f"{k}={row[k]}" for k in ("samples", "batch", "eps", "strength", "T", "estimate", "error", "noise")), flush=True)


def exact_strengths(args):
    X, E, f, e, w = nucleus(args)
    print("E", round(E, 2), "radius", round(radius(X.p, f), 2), *(f"{x:.1f}:{y:.3f}" for x, y in zip(e, w) if y > 0.01*w.sum()))


def summary(args):
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            if not args.forms or r["form"] in args.forms:
                print(*(r[k] for k in ("a", "L", "q", "width", "dt", "form", "T", "eps", "error", "c_error", "t05")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--forms", nargs="+")
    for name in ("run", "approximate", "sampled", "exact"):
        s = sub.add_parser(name)
        s.add_argument("a", type=float)
        s.add_argument("L", type=int)
        s.add_argument("--q", type=int, nargs=3, default=[0, 0, 1])
        s.add_argument("--forms", nargs="+", default=["1:none", "1:field", "2:none", "2:field"])
        s.add_argument("--dt", type=float, default=0.01)
        s.add_argument("--t-max", type=float, default=0.6)
        s.add_argument("--width", type=float, default=2.0)
        s.add_argument("--workers", type=int, default=4)
        if name != "exact":
            s.add_argument("--engine", choices=ENGINES, default=DEFAULTS["engine"])
            s.add_argument("--picture", choices=PICTURES, default=DEFAULTS["picture"])
            s.add_argument("--dtype", choices=["complex128", "complex64"], default=DEFAULTS["dtype"])
        if name == "sampled":
            s.add_argument("--samples", type=int, nargs="+", default=[1000, 10000, 100000])
            s.add_argument("--batches", type=int, default=3)
    args = ap.parse_args()
    dict(run=run, approximate=approximate, sampled=sampled, exact=exact_strengths, summary=summary)[args.part](args)
