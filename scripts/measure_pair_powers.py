"""The product B(t)^N of separately evolved pairs with a cutoff of the rank, as a function of epsilon and of the number of pairs.

    python scripts/measure_pair_powers.py A_FM N_R L_MAX [--pairs N ...] [--rank R ...] [--t-max T] [--dt DT] [--eps EPS ...]

The correlator is <0| O(t/2) times its transpose (form half of measure_pair_blocks.py) with O = B^N (rlm3d/pair_powers.py). The coupling is C(r_n), which is tuned to the deuteron with
scattering_couplings. The rows are appended to data/explore_pair_powers.csv, and items that are in the file are skipped. The correlators at intervals of dt are saved
in data/explore_pair_powers_a<A>_l<L_MAX>_Nr<N_R>_dt<DT>_T<T>_N<N>_r<R>.npz. The correlators are divided by the value at t = 0.

rank      largest number of annihilation operators in B(t)
C, err    magnitude of the Fourier transform of the exact correlator and of the error at the threshold of N deuterons. The evolution time is 4/eps (T_eps).
t_1, t_10 first time with an error of the correlator above 0.01 and 0.1. It is empty if the error is smaller up to T.
max_err   largest error up to T, and late_C is the largest exact correlator in the second half of the evolution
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
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.pair_powers import PairPowers  # noqa: E402
from rlm3d.tuning import E_DEUTERON, scattering_couplings  # noqa: E402


def fourier(x, dt, energy, eps):
    """int_0^(4/eps) dt exp(i (E + i eps) t) x(t) with the trapezoidal rule."""
    n = round(4/eps/dt)
    w = np.full(n + 1, dt)
    w[[0, -1]] /= 2
    return np.sum(w*np.exp((1j*energy - eps)*np.arange(n + 1)*dt)*x[:n + 1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--pairs", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--rank", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--t-max", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--eps", type=float, nargs="+", default=[8.0, 4.0, 2.0, 1.0])
    args = ap.parse_args()
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, T=args.t_max, dt=args.dt)
    out = ResultsFile(ROOT/"data/explore_pair_powers.csv", [*head, "pairs", "rank", "eps"])
    runs = [(N, r) for N in args.pairs for r in args.rank if r < 2*N and not all(out.has(dict(head, pairs=N, rank=r, eps=e)) for e in args.eps)]
    if not runs:
        sys.exit()
    p = scattering_couplings(Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    B = PairPowers(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t), max(args.pairs))
    n, start = round(args.t_max/args.dt), time.perf_counter()
    times, exact, got = np.arange(n + 1)*args.dt, {}, {x: [] for x in runs}
    for N in sorted({N for N, _ in runs}):
        x = B.source(N)
        y, exact[N] = x.ravel().astype(complex), []
        for k in range(n + 1):
            exact[N].append(np.sum(y*y)/np.sum(x*x))
            y = B.evolve(y, (N, N), args.dt/2)
    print("exact", round(time.perf_counter() - start), "s", flush=True)
    for terms in B.coefficients(args.dt/2, n, max(r for _, r in runs)):
        for N, r in runs:
            y = B.power({q: R for q, R in terms.items() if sum(q) + 2 <= r}, N)
            got[N, r].append(np.sum(y*y)/np.sum(B.source(N)**2))
    for N, r in runs:
        C, z = np.array(exact[N]), np.array(got[N, r])
        name = f"explore_pair_powers_a{args.a:g}_l{args.l_max}_Nr{args.n_r}_dt{args.dt:g}_T{args.t_max:g}_N{N}_r{r}.npz"
        if not (ROOT/"data"/name).exists():
            save_new(ROOT/"data"/name, t=times, exact=C, product=z)
        err = np.abs(z - C)
        first = [times[err > e][0].round(4) if (err > e).any() else "" for e in (0.01, 0.1)]
        ratios = []
        for eps in args.eps:
            a, b = (abs(fourier(q, args.dt, N*E_DEUTERON, eps)) for q in (C, z - C))
            item = dict(head, pairs=N, rank=r, eps=eps)
            ratios.append(round(b/a, 4))
            if not out.has(item):
                out.append(dict(item, T_eps=4/eps, C=f"{a:.3e}", err=f"{b:.3e}", t_1=first[0], t_10=first[1], max_err=f"{err.max():.3e}", late_C=f"{np.abs(C[n//2:]).max():.3e}"))
        print(args.a, args.n_r, args.l_max, "pairs", N, "rank", r, "t_1, t_10", *first, "max err %.2g late C %.2g" % (err.max(), np.abs(C[n//2:]).max()), "err/C for eps", args.eps, [float(x) for x in ratios], "s",
              round(time.perf_counter() - start), flush=True)
