"""The three-body coupling at the first radius for a small wall, as a function of l_max (Stage 10).

    python scripts/scan_three_body_cutoff.py A_FM L_MAX [--wall W] [--omega W]

The profile D(r_n) of the condition for the 0s state is computed without the restriction to positive values and
appended to data/stage11_cutoff.csv. The file data/stage10_cutoff.csv contains results with a wrong weight of the point states
(profile_at in exact3b.py). The dependence on the wall has to be tested with the same script.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.exact3b import ThreeNucleons  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.three_body_continuum import E_TRITON  # noqa: E402
from rlm3d.tuning import three_nucleon_couplings  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--wall", type=float, default=4.5)
    ap.add_argument("--omega", type=float, default=4.0)
    args = ap.parse_args()
    item = dict(a=args.a, l_max=args.l_max, omega=args.omega, wall=args.wall)
    out = ResultsFile(ROOT/"data/stage11_cutoff.csv", list(item))
    if out.has(item):
        sys.exit()
    p = three_nucleon_couplings(Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max,
                                       omega=args.omega, c_s=0, c_t=0))
    T = ThreeNucleons(p, "doublet")
    d, residual, _ = T.tune_profile(E_TRITON, positive=False)
    row = dict(item, cutoff=round(args.l_max/args.a, 3), d_1=round(d[0], 2), d_1_scaled=round(d[0]/args.a**2, 2),
               residual=f"{residual:.0e}", d_3=" ".join(f"{x:.4g}" for x in d))
    out.append(row)
    print(row, flush=True)
