"""The triton with a tuned three-body contact interaction in the exact reference (Stage 10).

    python scripts/scan_triton.py FORM A_FM L_MAX [--omega W] [--wall W] [--floor F] [--levels K] [--pair] [--cutoff LAMBDA]

FORM is constant, profile (D(r_n) from the condition for the 0s state of the center of mass, where it is
positive), or raw (the same condition at all radii where the 0s state is above the floor). The results are
appended to data/stage11_triton.csv, and items that are in the file are skipped. The two-body couplings
are those of three_nucleon_couplings, and D is tuned to -8.482 MeV. With --pair the couplings C(L, r_n) of
pair_coupling.py are used, and the results are appended to data/stage11_triton_pair.csv. With --cutoff
the angular momenta are restricted to l <= min(L_MAX, LAMBDA r), with LAMBDA in fm^-1, the couplings C(L, r_n) are used, and the
results are appended to data/stage11_triton_cutoff.csv. No operator is truncated. The files data/stage10_triton.csv, data/stage12_triton.csv, and
data/stage12_triton_cutoff.csv contain results of the forms profile and raw with a wrong weight of the point states (profile_at in exact3b.py).

energy        lowest level minus 3 omega/2 in MeV
cm_ratio      expectation value of the center-of-mass penalty divided by 3 omega/4, which is 1 for the 0s state
rms           root mean square distance of the nucleons from their center of mass in fm
rms_exact     the same quantity in the continuum with interactions of zero range
split         energies of the next levels relative to the lowest one in MeV
residual      relative residual of the linear equation of the profile
scale         number by which the profile is multiplied to obtain the energy of the triton
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.exact3b import ThreeNucleons  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.three_body_continuum import E_TRITON, ThreeBody  # noqa: E402
from rlm3d.pair_coupling import allowed, pair_couplings  # noqa: E402
from rlm3d.tuning import (E_DEUTERON, E_TUNE, SCATTERING_LENGTH, target_inverse,  # noqa: E402
                          three_nucleon_couplings)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("form", choices=["constant", "profile", "raw"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("--omega", type=float, default=4.0)
    ap.add_argument("--wall", type=float, default=9.0)
    ap.add_argument("--floor", type=float, default=1e-3)
    ap.add_argument("--levels", type=int, default=1)
    ap.add_argument("--pair", action="store_true")
    ap.add_argument("--cutoff", type=float)
    args = ap.parse_args()
    item = dict(form=args.form, a=args.a, l_max=args.l_max, omega=args.omega, wall=args.wall, floor=args.floor)
    name = "stage11_triton_pair" if args.pair else "stage11_triton"
    if args.cutoff is not None:
        item["cutoff"], name = args.cutoff, "stage11_triton_cutoff"
    out = ResultsFile(ROOT/f"data/{name}.csv", list(item))
    if out.has(item):
        sys.exit()
    start = time.time()
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=args.omega, c_s=0, c_t=0, n_nucleons=3)
    pair = args.pair or args.cutoff is not None
    T = ThreeNucleons(p if pair else three_nucleon_couplings(p), "doublet", allowed=allowed(p, args.cutoff))
    if pair:
        T.set_contact([pair_couplings(p, E_DEUTERON, cutoff=args.cutoff),
                       pair_couplings(p, E_TUNE, target_inverse(E_TUNE, SCATTERING_LENGTH["1S0"], p.m_n),
                                      cutoff=args.cutoff)])
    bare, u = T.lowest(tol=1e-5)
    residual, scale = 0.0, 1.0
    if args.form == "constant":
        _, _, x = T.tune_constant(E_TRITON, guess=300.0)
    else:
        _, residual, scale = T.tune_profile(E_TRITON, floor=args.floor, positive=args.form == "profile")
        x = None
    e, v = T.lowest(k=args.levels, v0=x, tol=1e-7)
    ratio, rms = T.observables(v[:, 0])
    row = dict(item, states=T.dim if T.mask is None else int(T.mask.sum())*T.ns, bare=round(bare[0], 3), energy=round(e[0], 4), cm_ratio=round(ratio, 4),
               rms=round(rms, 4), rms_exact=round(ThreeBody("doublet", 60.0).radius(), 4),
               split=" ".join(f"{x:.3f}" for x in e[1:] - e[0]), residual=f"{residual:.0e}",
               scale=round(scale, 4),
               d_3=" ".join(f"{x:.4g}" for x in T.d_3), time=round(time.time() - start, 1))
    out.append(row)
    print({k: row[k] for k in row if k not in ("floor", "rms_exact")}, flush=True)
