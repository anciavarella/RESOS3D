"""The products B(t)^2 and B(t)^3 of separately evolved pairs with a cutoff of the rank, compared with the exact evolution.

    python scripts/measure_three_pairs.py A_FM N_R L_MAX PAIRS [--t-max T] [--dt DT] [--form full half] [--rank R ...]

The operator B annihilates a proton and a neutron at one point (NucleonPairs in rlm3d/pair_blocks.py). B(t) with rank 4 is exact for two pairs, and the test shows the accuracy of these operators
for three pairs. No coefficient is removed because of its size. The rows are appended to data/explore_three_pairs.csv, and items that are in the file are skipped.
The coupling is C(r_n), which is tuned to the deuteron with scattering_couplings.

form      full: <0| O(t) from the blocks at the time t. half: the product of <0| O(t/2) with its transpose.
rank      largest number of annihilation operators in B(t)
err       largest error of the correlator up to T, divided by the value at t = 0
C_E, err_E    magnitude of the Fourier transform of the exact correlator and of the error at the energy E above the threshold of all deuterons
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
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_blocks import NucleonPairs  # noqa: E402
from rlm3d.tuning import E_DEUTERON, scattering_couplings  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("pairs", type=int)
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--rank", type=int, nargs="*")
    ap.add_argument("--form", nargs="+", default=["full", "half"])
    args = ap.parse_args()
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, pairs=args.pairs, eps=args.eps, T=args.t_max, dt=args.dt)
    out = ResultsFile(ROOT/"data/explore_three_pairs.csv", [*head, "form", "rank"])
    p = scattering_couplings(Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    Q = NucleonPairs(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t), args.pairs)
    x = Q.source()
    sink, times = Q.antisymmetrize(x), np.arange(round(args.t_max/args.dt) + 1)*args.dt
    norm, y, exact = np.sum(sink*x), x.astype(complex), []
    for t in times:
        exact.append(np.sum(sink*y)/norm)
        y = Q.evolve(y, tuple(range(2*args.pairs)), args.dt)
    exact, start = np.array(exact), time.perf_counter()
    w = np.full(len(times), args.dt)
    w[[0, -1]] /= 2
    kernel = w*np.exp(np.outer(1j*(args.pairs*E_DEUTERON + np.array([0.0, 4.0])) - args.eps, times))
    for form, rank in [(f, n) for f in args.form for n in args.rank or range(2, 2*args.pairs)]:
        item = dict(head, form=form, rank=rank)
        if out.has(item):
            continue
        err = []
        for t in times:
            y = Q.product(x, t if form == "full" else t/2, rank)
            err.append(np.sum((sink if form == "full" else Q.antisymmetrize(y))*y)/norm)
        err = np.array(err) - exact
        C, e = np.abs(kernel @ exact), np.abs(kernel @ err)
        out.append(dict(item, err=f"{np.abs(err).max():.3e}", C_0=f"{C[0]:.3e}", err_0=f"{e[0]:.3e}", C_4=f"{C[1]:.3e}", err_4=f"{e[1]:.3e}"))
        early = [round(float(np.abs(err[:n]).max()), 4) for n in np.searchsorted(times, np.array([0.05, 0.1, 0.2, 0.5]) + 1e-9)]
        print(args.n_r, args.l_max, "pairs", args.pairs, form, "rank", rank, "err at t<=.05,.1,.2,.5:", early, "max", np.abs(err).max().round(4), "Fourier err/C", (e/C).round(4), "s", round(time.perf_counter() - start), flush=True)
