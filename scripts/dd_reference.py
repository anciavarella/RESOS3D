"""Correlators of two deuterons with S = 2 from the exact state of four nucleons (rlm3d/exact4b.py), only as a reference.

    python scripts/dd_reference.py compute A_FM L_MAX WALL [--steps N] [--spacing D] [--largest RHO]

The operator i creates two pairs at the points x and y with the function phi_0s(R) exp(-(rho - rho_i)^2/(2 w^2)), where R is the center of the pairs, rho
their distance, and w = 0.75 D. The Lanczos coefficients of the full correlator and of the one without the exchange of nucleons are saved in
data/explore_dd_reference_<a>_<l_max>_<wall>.npz. They determine the correlators at all real times and all complex energies.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, Params  # noqa: E402
from rlm3d.dd_estimator import run  # noqa: E402
from rlm3d.exact4b import TwoDeuterons  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

OMEGA = 1.0


def compute(args, path):
    t = time.time()
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=OMEGA, c_s=0, c_t=0, n_nucleons=4)
    T = TwoDeuterons(p, pair_couplings(p, E_DEUTERON))
    centers = np.arange(0, args.largest + 1e-9, args.spacing)
    out = run(T, centers, 0.75*args.spacing, args.steps)
    np.savez(path, **out, omega=OMEGA, a=args.a, l_max=args.l_max, wall=args.wall)
    print(path.name, "amplitudes", T.dim, "sources", len(centers), "seconds", round(time.time() - t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["compute"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--spacing", type=float, default=2.5)
    ap.add_argument("--largest", type=float, default=20.0)
    args = ap.parse_args()
    path = ROOT/f"data/explore_dd_reference_{args.a:g}_{args.l_max}_{args.wall:g}.npz"
    if path.exists():
        sys.exit(f"{path} exists")
    compute(args, path)
