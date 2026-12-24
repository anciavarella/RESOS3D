"""The evolution of several pairs with a truncated exponent as a function of the number of segments, compared with the Trotter step and the exact evolution.

    python scripts/measure_pair_exponent.py A_FM N_R L_MAX [--pairs N ...] [--kind trotter 2 3 4] [--segments N ...] [--length TAU ...] [--t-max T] [--dt DT] [--eps EPS ...]

The correlator is that of measure_pair_powers.py for the operator B^N. The state is stored for all nucleons (rlm3d/pair_exponent.py), so that the test shows the accuracy of the
exponent and not a reduction of the cost. The rows are appended to data/explore_pair_exponent.csv, and items that are in the file are skipped.

kind      trotter: symmetric Trotter step with the contact interaction. 2, 3, and 4: exponent with the terms of at most this number of nucleons.
segments  number of equal segments for every t. "tau<=X" is the smallest number of segments that are not longer than X in MeV^-1.
phase     largest phase of the logarithm. The exponent is not continuous if it reaches pi. For the Trotter step it is the largest phase of the interaction.
C, err    magnitude of the Fourier transform of the exact correlator and of the error at the threshold of N deuterons, with the evolution time 4/eps
t_1, t_10 first time with an error of the correlator above 0.01 and 0.1. It is empty if the error is smaller up to T.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_pair_powers import fourier  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_exponent import ExponentialEvolution  # noqa: E402
from rlm3d.pair_powers import PairPowers  # noqa: E402
from rlm3d.tuning import E_DEUTERON, scattering_couplings  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--pairs", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--kind", nargs="+", default=["trotter", "2"])
    ap.add_argument("--segments", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--length", type=float, nargs="*", default=[])
    ap.add_argument("--t-max", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--eps", type=float, nargs="+", default=[8.0, 4.0, 2.0, 1.0])
    args = ap.parse_args()
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, T=args.t_max, dt=args.dt)
    out = ResultsFile(ROOT/"data/explore_pair_exponent.csv", [*head, "pairs", "kind", "segments", "eps"])
    p = scattering_couplings(Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    B = PairPowers(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t), max(args.pairs))
    times, start = np.arange(round(args.t_max/args.dt) + 1)*args.dt, time.perf_counter()
    exact, source = {}, {N: B.source(N) for N in args.pairs}
    for N, x in source.items():
        y, exact[N] = x.ravel().astype(complex), []
        for _ in times:
            exact[N].append(x.ravel() @ y/np.sum(x*x))
            y = B.evolve(y, (N, N), args.dt)
        exact[N] = np.array(exact[N])
    for kind in args.kind:
        U = ExponentialEvolution(B, "trotter") if kind == "trotter" else ExponentialEvolution(B, order=int(kind))
        for label in [str(n) for n in args.segments] + [f"tau<={x:g}" for x in args.length]:
            for N, x in source.items():
                items = [dict(head, pairs=N, kind=kind, segments=label, eps=e) for e in args.eps]
                if all(out.has(i) for i in items):
                    continue
                z, largest = [1.0], 0.0
                m = 0 if label.isdigit() else round(args.dt/float(label[5:]))
                if m and abs(m*float(label[5:]) - args.dt) < 1e-9:           # all times are obtained with one evolution
                    states, largest = U.evolve(x, N, args.dt/m, m*(len(times) - 1), record=True)
                    z += [np.sum(x*y)/np.sum(x*x) for y in states[m - 1::m]]
                for t in times[len(z):]:
                    n = int(label) if label.isdigit() else int(np.ceil(t/float(label[5:]) - 1e-9))
                    y, phase = U.evolve(x, N, t/n, n)
                    z.append(np.sum(x*y)/np.sum(x*x))
                    largest = max(largest, phase)
                error = np.array(z) - exact[N]
                size, ratios = np.abs(error), []
                first = [times[size > e][0].round(4) if (size > e).any() else "" for e in (0.01, 0.1)]
                for item in items:
                    a, b = (abs(fourier(q, args.dt, N*E_DEUTERON, item["eps"])) for q in (exact[N], error))
                    ratios.append(round(float(b/a), 5))
                    if not out.has(item):
                        out.append(dict(item, T_eps=4/item["eps"], C=f"{a:.3e}", err=f"{b:.3e}", t_1=first[0], t_10=first[1], max_err=f"{size.max():.3e}", phase=f"{largest:.3f}"))
                print(args.a, args.n_r, args.l_max, "N", N, kind, "seg", label, "t1,t10", *first, "max %.1e" % size.max(), "phase %.2f" % largest, "err/C", ratios, "s", round(time.perf_counter() - start), flush=True)
