"""Neutron-deuteron amplitude of the quartet channel from the LSZ reduction in the exact reference (Stage 12).

    python scripts/scan_nd.py COUPLING A_FM L_MAX WALL [--omega W] [--momenta N] [--steps N]

COUPLING is pair (C(L, r_n) of pair_coupling.py) or radial (C(r_n) of three_nucleon_couplings). The momenta are
n pi/rho_max with rho_max = 3 (wall + a)/2 and n = 1, ..., N. The results are appended to data/stage12_nd.csv, one row
for each complex energy, and items that are in the file are skipped. No operator is truncated.

e_0, slope    threshold and kinetic energy of the deuteron and the neutron from the disconnected correlator
t_error       largest |T/T_exact - 1| for the two smallest momenta, with T_exact from the STM equation
k_cot         k cot(delta) in fm^-1 from the interpolation, and k_cot_exact from the STM equation
k_cot_interp  the same interpolation applied to T_exact, which measures the error of the interpolation
k_cot_diag    k cot(delta) if only the diagonal elements of D_disc are used in the amputation
ratio         T/T_exact for the smallest momentum
converged     relative change of the amplitude if 20 percent of the Lanczos steps are removed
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
from rlm3d.nd_estimator import NeutronDeuteron, on_shell  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import E_DEUTERON, three_nucleon_couplings  # noqa: E402

ENERGIES = (-1 + 1j, 0.5 + 1j, 1 + 1j, 1 + 2j, 2 + 2j)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("coupling", choices=["pair", "radial"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--omega", type=float, default=4.0)
    ap.add_argument("--momenta", type=int, default=4)
    ap.add_argument("--steps", type=int, default=250)
    args = ap.parse_args()
    item = dict(coupling=args.coupling, a=args.a, l_max=args.l_max, wall=args.wall, omega=args.omega,
                momenta=args.momenta, steps=args.steps)
    out = ResultsFile(ROOT/"data/stage12_nd.csv", list(item))
    if out.has(item):
        sys.exit()
    start = time.time()
    p = three_nucleon_couplings(Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=args.omega,
                                       c_s=0, c_t=0))
    N = NeutronDeuteron(p, np.arange(1, args.momenta + 1)*np.pi/(1.5*(p.n_r + 1)*p.a))
    if args.coupling == "pair":
        N.set_coupling(pair_couplings(p, E_DEUTERON))
    N.run(args.steps)
    exact = ThreeBody("quartet")
    e_0, slope = N.threshold(exact, E_DEUTERON)
    rows = []
    for E in ENERGIES:
        T, T_exact = N.amplitude(E, e_0), exact.amputated(N.k, N.k, E)
        T_diag, T_short = N.amplitude(E, e_0, diagonal=True), N.amplitude(E, e_0, n=int(0.8*args.steps))
        value = dict(k_cot=on_shell(N.k, E, exact, T), k_cot_exact=exact.k_cot_delta(E),
                     k_cot_interp=on_shell(N.k, E, exact, T_exact),
                     k_cot_diag=on_shell(N.k, E, exact, T_diag))
        rows.append(dict(item, states=N.T.dim, e_0=round(e_0, 4), slope=round(slope, 4), energy=f"{E:.3g}",
                         t_error=round(np.abs(T/T_exact - 1)[:2, :2].max(), 4),
                         **{k: f"{v:.4f}" for k, v in value.items()},
                         ratio=f"{(T/T_exact)[0, 0]:.4f}", converged=f"{np.abs(T_short/T - 1).max():.0e}",
                         time=round(time.time() - start, 1)))
    for row in rows:
        out.append(row)
        print({k: row[k] for k in ("coupling", "a", "l_max", "wall", "omega", "e_0", "slope", "energy", "t_error", "k_cot",
                                   "k_cot_exact", "k_cot_interp", "k_cot_diag", "converged", "time")}, flush=True)
