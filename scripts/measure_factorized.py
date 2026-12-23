"""Correlator of two deuterons with total spin 2 from separately evolved operators against the exact evolution.

    python scripts/measure_factorized.py A_FM N_R L_MAX [--omega W] [--t-max T] [--dt DT] [--k K] [--eps EPS]
    python scripts/measure_factorized.py counts

The interpolating operator contains two pairs at one point each (FourNucleons.source), and the coupling C_3S1(r_n) is that of
scattering_couplings, which is tuned to the pole of the deuteron. The rows are appended to data/explore_dd_factorized.csv, and items that are in
the file are skipped. The correlators are divided by the value at t = 0. The evolution is continuous in time, and no coefficient is
removed. These sizes test the factorization and not the scattering of two deuterons.

form      nucleon: product of c(t) with at most `rank` annihilation operators in each. pair: product of the operators (c c)(t).
conn      magnitude of the exact connected correlator, i.e. without the propagation of two deuterons that do not interact
err       magnitude of the error of the correlator
A row with t = "fourier" contains the same quantities for the Fourier transform at the threshold energy -2 B_d + i eps with the
evolution time T, where conn and err are in MeV^-1.

The part counts writes the numbers of coefficients to data/explore_dd_counts.csv.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.factorized import FourNucleons, coefficient_counts  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.tuning import E_DEUTERON, scattering_couplings  # noqa: E402

FORMS = [("nucleon", 1), ("nucleon", 2), ("nucleon", 3), ("pair", 2), ("pair", 3)]


def counts():
    out = ResultsFile(ROOT/"data/explore_dd_counts.csv", ["n_r", "l_max"])
    for l_max, n_r in [(1, 5), (2, 5), (2, 10), (4, 10), (12, 15)]:
        states, ranks = coefficient_counts(n_r, l_max)
        row = dict(n_r=n_r, l_max=l_max, states=states, **{f"rank_{r}": x for r, x in ranks.items()})
        print(row)
        if not out.has(row):
            out.append(row)


def measure(args):
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=args.omega, k=args.k, b=args.b, eps=args.eps, T=args.t_max, dt=args.dt)
    out = ResultsFile(ROOT/"data/explore_dd_factorized.csv", [*head, "form", "rank", "t"])
    if out.has(dict(head, form="pair", rank=3, t="fourier")):
        return
    p = scattering_couplings(Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=args.omega, c_s=0, c_t=0, n_nucleons=3))
    Q = FourNucleons(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t))
    x = Q.source(args.k, args.b)
    sink = 4*Q.antisymmetrize(x)
    full, pairs = (0, 1, 2, 3), ((0, 1), (2, 3))
    times = np.arange(round(args.t_max/args.dt) + 1)*args.dt
    norm, start = np.sum(sink*x), time.perf_counter()
    exact, disc, got = [], [], {f: [] for f in FORMS}
    y = x.astype(complex)
    for n, t in enumerate(times):
        if n:
            y = Q.evolve(y, full, args.dt)
        exact.append(np.sum(sink*y)/norm)
        disc.append(2*np.sum(x*Q.evolve(Q.evolve(x.astype(complex), (0, 1), t), (2, 3), t))/norm)
        for form, rank in FORMS:
            z = Q.factorized(x, t, rank - (1 if form == "nucleon" else 2), form)
            got[form, rank].append(np.sum(sink*z)/norm)
    exact = np.array(exact)
    conn = exact - np.array(disc)
    weight = np.full(len(times), args.dt)
    weight[[0, -1]] /= 2
    kernel = weight*np.exp(1j*(2*E_DEUTERON + 1j*args.eps)*times)
    print(head, "seconds", round(time.perf_counter() - start, 1))
    for (form, rank), z in got.items():
        err = np.array(z) - exact
        item = dict(head, form=form, rank=rank)
        for n in np.unique(np.linspace(0, len(times) - 1, 11).astype(int))[1:]:
            out.append(dict(item, t=round(times[n], 6), exact=f"{abs(exact[n]):.4e}", conn=f"{abs(conn[n]):.4e}", err=f"{abs(err[n]):.4e}"))
        F = [abs(kernel @ q) for q in (exact, conn, err)]
        out.append(dict(item, t="fourier", exact=f"{F[0]:.4e}", conn=f"{F[1]:.4e}", err=f"{F[2]:.4e}"))
        early = [np.abs(err[:n]).max() for n in np.searchsorted(times, np.array([0.05, 0.1, 0.2, 0.5, 1.0]) + 1e-9)]
        print(f"  {form:8s} {rank}  max err up to t = 0.05, 0.1, 0.2, 0.5, 1:", *(f"{e:.1e}" for e in early),
              f" fourier err/conn {F[2]/F[1]:.2e}", flush=True)
    print("  conn at the same times:", *(f"{np.abs(conn[:n]).max():.1e}" for n in np.searchsorted(times, np.array([0.05, 0.1, 0.2, 0.5, 1.0]) + 1e-9)))


if __name__ == "__main__":
    if sys.argv[1:] == ["counts"]:
        counts()
        sys.exit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--omega", type=float, default=0.0)
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--k", type=float, default=0.2, help="relative momentum of the source in fm^-1")
    ap.add_argument("--b", type=float, default=4.0, help="width of the center of mass of the source in fm")
    ap.add_argument("--eps", type=float, default=4.0)
    measure(ap.parse_args())
