"""Two deuterons with S = 2 from separately evolved products c c whose small coefficients are removed before the multiplication.

    python scripts/measure_pair_blocks.py A_FM N_R L_MAX [--t-max T] [--dt DT] [--delta D ...]

The blocks are evolved exactly (rlm3d/pair_blocks.py). The rows are appended to data/explore_pair_blocks.csv, and items that are in the file are skipped.
The correlators are divided by the value at t = 0. These sizes test the truncation and not the scattering of two deuterons.

form      full: <0| O(t) from the blocks at the time t. half: the product of <0| O(t/2) with its transpose.
method    blocks: the coefficients of the blocks below delta are removed. state: the amplitudes of the exact state of four nucleons below delta are removed.
delta     relative to the norm of O. The coefficients of a block are multiplied by the weight of the block in O.
terms     largest number of coefficients of all blocks (or amplitudes) at one time. rank_2, rank_3, and rank_4 are the numbers at this time.
all_terms the same without a cutoff (above 1e-13)
one_block largest number of coefficients of one block
norm_r    sum of the squared coefficients of rank r relative to rank 2, averaged over the blocks, at the largest time that is used
err, conn largest error of the correlator and largest connected correlator
err_E, conn_E    the same for the Fourier transform at the energy E above the threshold of two deuterons
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_dd import ENERGIES, transform  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_blocks import PairBlocks, truncated_product  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--t-max", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--delta", type=float, nargs="+", default=[0.0, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6])
    ap.add_argument("--form", nargs="+", default=["full", "half"])
    args = ap.parse_args()
    head = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, eps=args.eps, T=args.t_max, dt=args.dt)
    out = ResultsFile(ROOT/"data/explore_pair_blocks.csv", [*head, "form", "method", "delta"])
    p = Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    start = time.perf_counter()
    B = PairBlocks(p, pair_couplings(replace(p, n_nucleons=3), E_DEUTERON))
    x = B.source()
    norm, times = np.sum(x*x), np.arange(round(args.t_max/args.dt) + 1)*args.dt
    exact = np.array([np.sum(x*B.evolve(x, t)) for t in times])/norm
    conn = exact - np.array([B.disconnected(t) for t in times])/norm
    size, size_E = np.abs(conn).max(), np.abs(transform(conn, args.dt, args.eps))
    prepared = [B.prepare(q) for q in range(len(B.labels))]
    for form in args.form:
        if all(out.has(dict(head, form=form, method=m, delta=d)) for m in ("blocks", "state") for d in args.delta):
            continue
        got, counts = {"blocks": [], "state": []}, {"blocks": [], "state": []}
        for t in times:
            s = t if form == "full" else t/2
            y = B.evolve(x, s)
            states, number, norms = truncated_product(B, prepared, s, args.delta)
            cut = [np.where(np.abs(y) < max(d, 1e-13)*np.sqrt(norm), 0, y) for d in args.delta]
            for method, z in (("blocks", states), ("state", cut)):
                got[method].append([np.sum(w*(x if form == "full" else w))/norm for w in z])
            counts["blocks"].append(number)
            counts["state"].append([np.count_nonzero(w) for w in cut])
        for method in got:
            G, N = np.array(got[method]), np.array(counts[method])
            total = N.sum((2, 3)) if method == "blocks" else N
            full = args.delta.index(0.0)
            for k, d in enumerate(args.delta):
                item = dict(head, form=form, method=method, delta=d)
                err = G[:, k] - exact
                err_E, i = np.abs(transform(err, args.dt, args.eps)), total[:, k].argmax()
                ranks = N[i, k].sum(0) if method == "blocks" else [""]*3
                row = dict(item, blocks=len(B.labels), terms=total[i, k], all_terms=total[:, full].max(), **{f"rank_{r + 2}": n for r, n in enumerate(ranks)},
                           one_block=N[:, k].sum(2).max() if method == "blocks" else "",
                           norm_3=f"{(norms[:, 1]/norms[:, 0]).mean():.3g}", norm_4=f"{(norms[:, 2]/norms[:, 0]).mean():.3g}",
                           conn=f"{size:.3e}", err=f"{np.abs(err).max():.3e}")
                for q, E in enumerate(ENERGIES):
                    row.update({f"conn_{E:g}": f"{size_E[q]:.3e}", f"err_{E:g}": f"{err_E[q]:.3e}"})
                if not out.has(item):
                    out.append(row)
                print(args.n_r, args.l_max, form, method, d, "terms", total[i, k], "of", row["all_terms"], *ranks, "one", row["one_block"], "err/conn", (np.abs(err).max()/size).round(4),
                      (err_E/size_E).round(4), "norms", row["norm_3"], row["norm_4"], "s", round(time.perf_counter() - start), flush=True)
