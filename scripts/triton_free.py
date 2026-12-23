"""The triton with the three-body coupling tuned without the penalty, in the exact reference (Stage 12).

    python scripts/triton_free.py A_FM LAMBDA WALL [--omega W ...] [--extra FM]

The angular momenta are restricted to l <= LAMBDA r (LAMBDA in fm^-1), and the couplings C(L, r_n) are used. The profile D(r_n)
is that of free_profile, and it is multiplied by one number for each omega such that the lowest level is at -8.482 MeV. The
results are appended to data/stage11_triton_free.csv, and items that are in the file are skipped. No operator is truncated. The file
data/stage12_triton_free.csv contains results with a wrong weight of the point states in the tuning (profile_at in exact3b.py).

unscaled      lowest level minus 3 omega/2 in MeV for the profile without the factor
scale         the factor
cm_ratio      expectation value of the penalty divided by 3 omega/4, which is 1 for the 0s state
split         energies of the next levels relative to the lowest one in MeV. The continuum has no level below the smaller of
              2 omega and 6.26 MeV.
rms, rms_1    root mean square distance of the nucleons from the center of mass for the two lowest levels in fm (1.22 in the continuum)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_coupling import doublet, free_profile  # noqa: E402
from rlm3d.three_body_continuum import E_TRITON  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("cutoff", type=float)
    ap.add_argument("wall", type=float)
    ap.add_argument("--omega", type=float, nargs="+", default=[4.0])
    ap.add_argument("--extra", type=float, default=2.0)
    args = ap.parse_args()
    items = [dict(a=args.a, cutoff=args.cutoff, wall=args.wall, omega=w, extra=args.extra) for w in args.omega]
    out = ResultsFile(ROOT/"data/stage11_triton_free.csv", list(items[0]))
    items = [x for x in items if not out.has(x)]
    D = None
    for item in items:
        start = time.time()
        n = round(args.wall/args.a)
        p = Params(a=args.a, n_r=n, l_max=int(args.cutoff*args.a*n + 1e-9), omega=item["omega"], c_s=0, c_t=0, n_nucleons=3)
        D = free_profile(p, args.cutoff, E_TRITON, args.extra) if D is None else D
        T = doublet(p, args.cutoff, D)
        bare, _ = T.lowest(tol=1e-5)
        scale, x = T.scale_profile(D, E_TRITON)
        e, v = T.lowest(k=3, v0=x, tol=1e-6)
        ratio, rms = T.observables(v[:, 0])
        row = dict(item, l_max=p.l_max, unscaled=round(bare[0], 3), scale=round(scale, 4), energy=round(e[0], 3), cm_ratio=round(ratio, 3),
                   split=" ".join(f"{q:.2f}" for q in e[1:] - e[0]), rms=round(rms, 3), rms_1=round(T.observables(v[:, 1])[1], 3),
                   d_3=" ".join(f"{q:.4g}" for q in D), time=round(time.time() - start, 1))
        out.append(row)
        print(*row.values(), flush=True)
