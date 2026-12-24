"""The neutron-deuteron scattering length of the quartet channel for small l_max and walls at omega = epsilon = 1 MeV.

    python scripts/scan_nd_size.py A_FM L_MAX WALL [--momenta N] [--steps N]

The calculation is that of scripts/nd_phase.py and scripts/nd_results.py with smaller sizes, and it is used to choose the
size for two deuterons. The columns of data/explore_nd_size.csv are the parameters, the number of momenta m that are used and the largest one (fm^-1),
the smallest overlap Z, the scattering length and the effective range of the fit (fm), the values of the
continuum with the same fit, the change if 20 percent of the Lanczos steps are removed, and the time in seconds.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from nd_phase import compute  # noqa: E402
from nd_results import FIT  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import effective_range, on_shell_exchange  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--momenta", type=int, default=4)
    ap.add_argument("--steps", type=int, default=340)
    args = ap.parse_args()
    exact, t = ThreeBody("quartet"), time.time()
    d = compute(args, exact)
    which = [int(np.argmin(abs(d["E"] - E))) for E in FIT]
    a_c, r_c = effective_range(FIT, np.array([exact.k_cot_delta(E) for E in FIT]), exact)
    out = ResultsFile(ROOT/"data/explore_nd_size.csv", ["a", "l_max", "wall", "m", "steps"])
    for m in range(2, args.momenta + 1):
        k, Z = d["k"][:m], d["Z"][:m]
        T = d["T"][:, :m, :m]*np.sqrt(np.abs(np.outer(Z, Z)))
        nodes = (0.0, 0.3) if m > 2 else (0.0,)
        a, r = effective_range(FIT, np.array([on_shell_exchange(k, d["E"][i], exact, T[i], nodes) for i in which]), exact)
        row = dict(a=args.a, l_max=args.l_max, wall=args.wall, m=m, steps=args.steps, k_max=round(k[-1], 3), z_min=round(Z.min(), 3),
                   a_fit=round(a, 3), r_fit=round(r, 3), a_continuum=round(a_c, 3), r_continuum=round(r_c, 3),
                   converged=f"{d['conv'][which].max():.0e}", time=round(time.time() - t, 1))
        if not out.has(row):
            out.append(row)
            print(*row.values())
