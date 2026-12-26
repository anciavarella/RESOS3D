"""Two deuterons with S = 2 on the cubic lattice from two separately evolved pair operators with a mean field from the other pair (rlm3d/pair_cubic.py).

    python scripts/measure_pair_cubic.py run A_FM L [--distance D | --momentum0] [--runs RANK:FIELD ...] [--t-max T] [--dt DT] [--every K] [--processes N]
    python scripts/measure_pair_cubic.py summary

The function F(R) of the distance is a Gaussian function with the center D in fm and the width 1.875 fm, as in measure_pair_field.py, or constant (--momentum0), which gives two deuterons with zero momentum. The correlator is
relative to that at t = 0 and is compared with the exact one. One row for each run is appended to data/explore_pair_cubic.csv, and runs that are in the file are skipped.

form       rank and field, for example 3:second. The rank 3 is the weight 4
t01, t10   largest time with an error below 0.01, and below 10 percent of the connected correlator from the time 0.02 MeV^-1, interpolated between the times. They are empty if the run ends before
i4 ...     int dt exp(-epsilon t) |error| divided by the same integral of the connected correlator up to the end of the run, for epsilon = 4, 10, and 20 MeV. This bounds the relative error of the Fourier transform only if
           the connected part has no cancellation
           The errors for epsilon = 1, 2, 4, and 10 MeV are appended to data/explore_pair_cubic_eps.csv (transform as f4, threshold for E = 0, full relative to the full correlator), and the correlators
           are saved in data/explore_pair_cubic_corr_*.npz
f4, f10    largest |G_error/G_connected| of the Fourier transforms int dt exp(i (E + 2 E_d + i epsilon) t) up to the end of the run at E = 0, 2, 5, and 10 MeV for epsilon = 4 and 10 MeV, where E_d is the energy of a deuteron
            A third entry "p" (3:both:p) uses two deuterons with zero momentum in place of the sum over their positions (only with --momentum0)
connected  the exact correlator minus that of two deuterons without an interaction and an exchange of nucleons between them
"""
import argparse
import csv
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.cubic import lattice_params  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.pair_cubic import TwoDeuterons, correlator, momentum_correlator  # noqa: E402

FILE = ROOT/"data/explore_pair_cubic.csv"


def crossing(t, x, limit):
    """The time at which x exceeds the limit for the first time, interpolated linearly, or an empty string."""
    i = np.flatnonzero(x > limit)
    if len(i) == 0:
        return ""
    k = i[0]
    return round(float(t[k - 1] + (t[k] - t[k - 1])*(limit - x[k - 1])/(x[k] - x[k - 1])) if k else float(t[0]), 4)


def run(args):
    p = lattice_params(args.a, args.L)
    D, n = TwoDeuterons(p), round(args.t_max/args.dt)
    r = D.distances()
    F = np.ones(len(r)) if args.momentum0 else np.exp(-(r - args.distance)**2/(2*1.875**2))
    t = args.dt*args.every*np.arange(n//args.every + 1)
    base = dict(a=p.a, L=p.L, source="momentum0" if args.momentum0 else f"{args.distance:g}", dt=args.dt, T=round(float(t[-1]), 6))
    out = ResultsFile(FILE, [*base, "form"])
    late_file = ResultsFile(ROOT/"data/explore_pair_cubic_eps.csv", [*base, "form", "eps"])
    forms = [x for x in args.runs if not out.has(base | dict(form=x))]
    if not forms:
        return
    source = D.source(F)
    steps = max(2, int(np.ceil((t[1] - t[0])/0.005*(4/p.a)**2)))
    exact = D.exact(source, t, steps)
    check = np.abs(D.exact(source, t, 2*steps) - exact).max()
    part = exact - D.disconnected(F, t)/D.norm(F, source)
    connected = np.abs(part)
    print(f"reference +- {check:.0e}, energy of the deuteron {D.energy[0, 0, 0]:.3f} MeV, connected", *connected.round(4), flush=True)
    with get_context("fork").Pool(args.processes) as pool:
        for form in forms:
            start, (rank, field, *kind) = time.time(), form.split(":")
            jobs = [(D, F, source, int(rank), field, args.dt, n, args.every, k) for k in range(len(D.orbits()))]
            if kind:
                if not args.momentum0:
                    raise ValueError("the form with momenta requires --momentum0")
                c = momentum_correlator(D, (0, 0, 0), int(rank), field, args.dt, n, args.every, np.complex64 if p.L > 3 else complex)
            else:
                c = sum(pool.map(one, jobs, chunksize=1))
            err = np.abs(c/c[0] - exact)
            transform = lambda y, eps: np.array([np.sum(w*np.exp(1j*(E + 2*D.energy[0, 0, 0] + 1j*eps)*t)*y) for E in (0, 2, 5, 10)])
            rel, w = err/connected, np.full(len(t), t[1])
            w[[0, -1]] /= 2
            late = t >= 0.02 - 1e-9
            row = base | dict(form=form, energy=round(D.energy[0, 0, 0], 3), t01=crossing(t, err, 0.01), t10=crossing(t[late], rel[late], 0.1))
            row |= {f"i{eps}": f"{np.sum(w*np.exp(-eps*t)*err)/np.sum(w*np.exp(-eps*t)*connected):.4f}" for eps in (4, 10, 20)}
            row |= {f"f{eps}": f"{np.abs(transform(c/c[0] - exact, eps)/transform(part, eps)).max():.4f}" for eps in (4, 10)}
            row |= dict(seconds=round(time.time() - start, 1), reference=f"{check:.0e}", err=" ".join(f"{x:.3e}" for x in err), connected=" ".join(f"{x:.3e}" for x in connected),
                        exact=" ".join(f"{abs(x):.3e}" for x in exact))
            out.append(row)
            head = base | dict(form=form)
            for eps in (1, 2, 4, 10):
                y = c/c[0] - exact
                item = head | dict(eps=eps)
                if not late_file.has(item):
                    late_file.append(item | dict(transform=f"{np.abs(transform(y, eps)/transform(part, eps)).max():.4f}", threshold=f"{np.abs(transform(y, eps)[0]/transform(part, eps)[0]):.4f}",
                                                 full=f"{np.abs(transform(y, eps)/transform(exact, eps)).max():.4f}"))
            name = ROOT/f"data/explore_pair_cubic_corr_a{p.a:g}_L{p.L}_{base['source']}_dt{args.dt:g}_T{base['T']:g}_{form.replace(':', '')}.npz"
            if not name.exists():
                save_new(name, t=t, corr=c/c[0], exact=exact, connected=part)
            print(form, *(f"{k}={row[k]}" for k in ("t01", "t10", "i4", "i10", "i20", "f4", "f10", "seconds")), "| error/connected", *rel.round(3), flush=True)


def one(job):
    """The contribution of one set of equivalent R to the correlator."""
    D, F, source, rank, field, dt, n, every, k = job
    pick = lambda f, jobs: [f(x) if i == k else 0 for i, x in enumerate(jobs)]
    return correlator(D, F, rank, field, dt, n, every, source, map=pick, relative=False, dtype=np.complex64 if D.p.L > 3 else complex)


def summary():
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            print(*(r[k] for k in ("a", "L", "source", "dt", "T", "form", "t01", "t10", "i4", "i10", "i20", "f4", "f10", "seconds")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("summary")
    s = sub.add_parser("run")
    s.add_argument("a", type=float)
    s.add_argument("L", type=int)
    s.add_argument("--distance", type=float, default=6.0)
    s.add_argument("--momentum0", action="store_true")
    s.add_argument("--runs", nargs="+", default=["3:none", "3:second", "3:both", "2:second"])
    s.add_argument("--t-max", type=float, default=0.5)
    s.add_argument("--dt", type=float, default=0.02)
    s.add_argument("--every", type=int, default=1)
    s.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()
    summary() if args.part == "summary" else run(args)
