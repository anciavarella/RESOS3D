"""Checks of the neutron-deuteron estimator with other interpolating operators and the overlap on the lattice (Stage 12).

    python scripts/check_nd_sources.py A_FM L_MAX WALL [--omega W] [--steps N] [--operators N]

The coupling is C(L, r_n), and the momenta are those of scan_nd.py. The operators are the deuteron on the lattice and the
nucleon (deuteron), and pairs of finite size at the energies -10 and -40 MeV (extended_pairs). The results are appended to
data/stage12_sources.csv, and items that are in the file are skipped. No operator is truncated.

kind = operator   ratio - 1 of the amplitude to that of the contact operator for the momentum k_i at the level of the lattice
                  plus i epsilon. The column value contains the linear extrapolation in epsilon from 0.25 and 0.5 MeV,
                  and off_shell contains the value at epsilon = 0.5 MeV.
kind = overlap    value is Z on the lattice divided by Z in the continuum for the momentum k_i.
kind = amplitude  value is T/T_exact for the momentum k_1 at the energy in name, and with_z is the same with Z on the lattice.
                  k_cot and k_cot_z are k cot(delta) in fm^-1 without and with Z on the lattice.
converged         change of the result if 20 percent of the Lanczos steps are removed (relative for kind = amplitude). It is empty
                  for the first rows of the file. The number of steps has to be increased with l_max, the wall, and 1/a^2.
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

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--operators", type=int, default=3)
    args = ap.parse_args()
    item = dict(a=args.a, l_max=args.l_max, wall=args.wall, omega=args.omega, steps=args.steps, operators=args.operators)
    out = ResultsFile(ROOT/"data/stage12_sources.csv", list(item))
    if out.has(item):
        sys.exit()
    start = time.time()
    p = three_nucleon_couplings(Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=args.omega,
                                       c_s=0, c_t=0))
    N = NeutronDeuteron(p, np.arange(1, 5)*np.pi/(1.5*(p.n_r + 1)*p.a))
    N.set_coupling(pair_couplings(p, E_DEUTERON)).run(args.steps)
    exact, cm = ThreeBody("quartet"), 1.5*p.omega
    e_0, _ = N.threshold(exact, E_DEUTERON)
    poles = N.poles(exact, E_DEUTERON).real + E_DEUTERON - e_0
    bound = N.extended_pairs(poles + e_0 + cm)
    Z = N.overlap(bound)/exact.overlap()
    rows = [dict(kind="overlap", name=f"k_{i + 1}", momentum=round(k, 4), value=f"{z:.4f}")
            for i, (k, z) in enumerate(zip(N.k, Z))]
    for E in (-1 + 1j, 0.5 + 1j, 1 + 1j):
        T, both = N.amplitude(E, e_0), np.sqrt(np.outer(Z, Z))
        short = N.amplitude(E, e_0, n=int(0.8*args.steps))
        ratio = (T/exact.amputated(N.k, N.k, E))[0, 0]
        rows.append(dict(kind="amplitude", name=f"{E:.3g}", momentum=round(N.k[0], 4), value=f"{ratio:.4f}",
                         with_z=f"{Z[0]*ratio:.4f}", converged=f"{np.abs(short/T - 1).max():.0e}", k_cot=f"{on_shell(N.k, E, exact, T):.4f}",
                         k_cot_z=f"{on_shell(N.k, E, exact, both*T):.4f}"))
    levels = [N.level(i, e_0, poles[i]) for i in (0, 1)]
    for name, energy in (("deuteron", None), ("-10 MeV", -10.0), ("-40 MeV", -40.0))[:args.operators]:
        R = N.run_operator(bound if energy is None else N.extended_pairs(energy + cm), args.steps)
        for i, E in enumerate(levels):
            def ratio(q, n=None):
                return N.operator_amplitude(E + 1j*q, e_0, R, n)[i, i]/N.amplitude(E + 1j*q, e_0, n=n)[i, i] - 1
            value, short = (2*ratio(0.25, n) - ratio(0.5, n) for n in (None, int(0.8*args.steps)))
            rows.append(dict(kind="operator", name=name, momentum=round(N.k[i], 4), level=round(E, 4), value=f"{value:.4f}",
                             off_shell=f"{ratio(0.5):.4f}", converged=f"{abs(short - value):.0e}"))
    empty = dict(level="", with_z="", k_cot="", k_cot_z="", off_shell="", converged="")
    for row in rows:
        row = dict(item, e_0=round(e_0, 4), **{k: row.get(k, "") for k in ("kind", "name", "momentum", "value", *empty)},
                   time=round(time.time() - start, 1))
        out.append(row)
        print(*[v for v in row.values() if v != ""], flush=True)
