"""The kinetic energy of the center of mass of the triton on the lattice without the penalty (Stage 11).

    python scripts/triton_kinetic.py A_FM LAMBDA WALL [--momentum K]

The profile D(r_n) for a triton at rest and the profile for a triton with the momentum K, which has the wavefunction j_0(K r), are
computed without the penalty. The energy of the second one is varied until the two profiles are equal at a radius. The energy relative
to that at rest divided by K^2/(6 m) is 1 in the continuum. It is computed for each radius by linear interpolation between two
energies, and the radii within 2 fm of the wall are not given. The angular momenta are restricted to l <= LAMBDA r. Rows are appended to
data/stage11_kinetic.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_coupling import doublet  # noqa: E402
from rlm3d.three_body_continuum import E_TRITON  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("cutoff", type=float)
    ap.add_argument("wall", type=float)
    ap.add_argument("--momentum", type=float, default=0.3)
    args = ap.parse_args()
    item = dict(a=args.a, cutoff=args.cutoff, wall=args.wall, momentum=args.momentum)
    out = ResultsFile(ROOT/"data/stage11_kinetic.csv", list(item))
    if out.has(item):
        sys.exit()
    n = round(args.wall/args.a)
    p = Params(a=args.a, n_r=n, l_max=int(args.cutoff*args.wall + 1e-9), omega=0.0, c_s=0, c_t=0, n_nucleons=3)
    T = doublet(p, args.cutoff)
    kinetic = HBARC**2*args.momentum**2/(6*p.m_n)
    rest = T.profile_at(E_TRITON, np.ones(n))
    moving = [T.profile_at(E_TRITON + x*kinetic, spherical_jn(0, args.momentum*T.r)) for x in (0.0, 1.0)]
    # 1/D is nearly linear in the energy
    ratio = (1/rest - 1/moving[0])/(1/moving[1] - 1/moving[0])
    use = T.r <= args.wall - 2 + 1e-9
    row = dict(item, l_max=p.l_max, kinetic=round(kinetic, 4), ratio=" ".join(f"{x:.2f}" for x in ratio[use]),
               d_3=" ".join(f"{x:.4g}" for x in rest))
    out.append(row)
    print(*row.values(), flush=True)
