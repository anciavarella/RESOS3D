"""Scattering length of two deuterons with total spin 2 from their energy in a harmonic trap.

    python scripts/dd_trap.py A_FM N_R L_MAX --trap W [W ...] [--coupling pair|radial] [--n-gauss N]

The lowest energy of the four nucleons is obtained from the integral equation for the amplitude of a pair at one point (rlm3d/dd_integral.py), with and without
the exchange of nucleons between the deuterons. The difference is the shift of the relative energy, which is 3/2 of the frequency for two
deuterons that do not interact. k cot(delta) follows from the formula for two particles in a harmonic trap. The coupling pair is C(L, r_n) of pair_coupling.py,
and radial is C(r_n) of scattering_couplings. Both are tuned to the pole of the deuteron without the trap. The rows are appended to
data/explore_dd_trap.csv, and items that are in the file are skipped. No operator is truncated.

e_disc     energy of two deuterons that do not interact in MeV. The value for separate centers of mass is 2 E_d + 3 trap, without the change of E_d in the trap
e_full     energy of the four nucleons in MeV
a_eff      -1/(k cot(delta)) in fm at the energy of the level
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.dd_integral import ALL, DISCONNECTED, Kernel, ground_state, trap_effective_range  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.tuning import E_DEUTERON, scattering_couplings  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("n_r", type=int)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--trap", type=float, nargs="+", default=[1.0])
    ap.add_argument("--coupling", choices=["pair", "radial"], default="pair")
    ap.add_argument("--n-gauss", type=int, default=4)
    args = ap.parse_args()
    p = Params(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3)
    if args.coupling == "pair":
        c = pair_couplings(p, E_DEUTERON)
    else:
        q = scattering_couplings(p)
        c = np.add(q.c_s, q.c_t)
    out = ResultsFile(ROOT/"data/explore_dd_trap.csv", ["a", "n_r", "l_max", "coupling", "trap", "n_gauss"])
    for trap in args.trap:
        row = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, coupling=args.coupling, trap=trap, n_gauss=args.n_gauss)
        if out.has(row):
            continue
        start = time.perf_counter()
        K = Kernel(p, c, trap)
        guess = 2*E_DEUTERON + 3*trap
        e_disc, _ = ground_state(K, guess - 0.5, guess, DISCONNECTED, n_gauss=args.n_gauss)
        e_full, _ = ground_state(K, e_disc + 0.2*trap, e_disc + 0.4*trap, ALL, n_gauss=args.n_gauss)
        e_disc, e_full = float(e_disc), float(e_full)
        kcot, k2 = (float(x) for x in trap_effective_range(1.5*trap + e_full - e_disc, trap))
        row.update(e_disc=round(e_disc, 5), e_full=round(e_full, 5), k2=round(k2, 6), k_cot_delta=round(kcot, 5), a_eff=round(-1/kcot, 4),
                   seconds=round(time.perf_counter() - start, 1))
        out.append(row)
        print(row, flush=True)
