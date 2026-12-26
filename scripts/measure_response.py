"""Density response of a model of helium-4 on the cubic lattice from the evolution of the probe with a mean field (rlm3d/probe_cubic.py and rlm3d/alpha_cubic.py).

    python scripts/measure_response.py run A_FM L --q QX QY QZ [--forms RANK:FIELD ...] [--dt DT] [--t-max T] [--width W]
    python scripts/measure_response.py exact A_FM L --q QX QY QZ      prints the exact strengths
    python scripts/measure_response.py summary [--forms ...]

The potential is fitted to -28.3 MeV for the nucleus at L = 4 and to a pair with the binding energy 0.4 MeV. The momentum of the probe is 2 pi/(L a) (QX, QY, QZ). The correlators are saved in data/explore_response_*.npz, and the
errors are appended to data/explore_response.csv. Runs that are in the file are skipped.

form     rank and field of the probe: 1:none is the free evolution of the struck nucleon, 1:field the mean field alone, 2:none the exact evolution of two nucleons without the others, and 2:field both. cut is the exact correlator that is set to
         zero after T
T        last time of the correlator in the Fourier transform in MeV^-1
error    largest |S(w) - S_exact(w)| for the excitation energies w from 0 to 80 MeV, divided by the largest value of S_exact, for the average over epsilon. S_exact contains all times
c_error  largest error of C(t) up to T divided by C(0)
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

from rlm3d.alpha_cubic import Alpha, averaged_response, fit_potential, radius  # noqa: E402
from rlm3d.cubic import CubicParams  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.probe_cubic import NucleusResponse  # noqa: E402

FILE = ROOT/"data/explore_response.csv"
W = np.arange(0, 80.1, 1.0)
TIMES = (0.1, 0.2, 0.3, 0.4, 0.6)
AVERAGES = (5, 10, 20)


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


def run(args):
    out = ResultsFile(FILE, ["a", "L", "q", "width", "dt", "form", "T", "eps"])
    base = dict(a=args.a, L=args.L, q="".join(map(str, args.q)), width=args.width, dt=args.dt)
    forms = [x for x in ["cut", *args.forms] if not out.has(base | dict(form=x, T=args.t_max, eps=AVERAGES[-1]))]
    if not forms:
        return
    X, E, f, e, w = nucleus(args)
    n = round(args.t_max/args.dt)
    t = args.dt*np.arange(n + 1)
    exact = np.exp(-1j*np.outer(t, e)) @ w
    R = NucleusResponse(X, f, args.q, args.width)
    momentum = 2*np.pi*np.linalg.norm(args.q)/(args.L*args.a)
    print(f"g = ({X.g[0]:.3f}, {X.g[1]:.3f}) MeV, E = {E:.2f} MeV, radius {radius(X.p, f):.2f} fm, q = {momentum:.2f} fm^-1, strength {w.sum():.3f}, mean energy {np.sum(e*w)/w.sum():.1f} MeV", flush=True)
    for form in forms:
        start = time.time()
        if form == "cut":
            c = exact
        else:
            rank, field = form.split(":")
            c = R.correlator(int(rank), field == "field", args.dt, n)
        name = ROOT/f"data/explore_response_a{args.a:g}_L{args.L}_q{base['q']}_w{args.width:g}_dt{args.dt:g}_{form.replace(':', '')}.npz"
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
    for name in ("run", "exact"):
        s = sub.add_parser(name)
        s.add_argument("a", type=float)
        s.add_argument("L", type=int)
        s.add_argument("--q", type=int, nargs=3, default=[0, 0, 1])
        s.add_argument("--forms", nargs="+", default=["1:none", "1:field", "2:none", "2:field"])
        s.add_argument("--dt", type=float, default=0.01)
        s.add_argument("--t-max", type=float, default=0.6)
        s.add_argument("--width", type=float, default=2.0)
        s.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    dict(run=run, exact=exact_strengths, summary=summary)[args.part](args)
