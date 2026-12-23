"""k cot(delta) of neutron-deuteron scattering in the quartet channel at the settled parameters (Stage 12).

    python scripts/nd_phase.py A_FM L_MAX WALL [--steps N] [--momenta N] [--use M]

The coupling is C(L, r_n) and omega = 1 MeV. The amplitudes at the fixed momenta are saved in
data/stage12_matrix_<a>_<l_max>_<wall>_<momenta>.npz, and an existing file is read and not computed again. The momenta k, the
energies E, the amplitudes T without Z, the overlap Z relative to the continuum, the threshold e0, and the largest relative
change of T if 20 percent of the Lanczos steps are removed (conv) are stored. No operator is truncated.

The first M momenta are used. The columns are k cot(delta) in fm^-1 of the STM equation, of the lattice with Z of the lattice
and on_shell_exchange, and the largest change if the nodes (0.3,) or (0.1, 0.5) or the polynomial are used in its place. The last column
is the largest |Z T/(Z T)_exact - 1|. A momentum is not usable if its Z is far from that of the others, since the pole of the pair and the
nucleon was then not found.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.nd_estimator import NeutronDeuteron, on_shell, on_shell_exchange  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

OMEGA = 1.0
ENERGIES = np.array([-1 + 1j, 0.25 + 1j, 0.5 + 1j, 0.75 + 1j, 1 + 1j, 0.5 + 0.5j, 1 + 0.5j, 0.5 + 1.5j, 1 + 1.5j])


def compute(args, exact):
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=OMEGA, c_s=0, c_t=0, n_nucleons=3)
    N = NeutronDeuteron(p, np.arange(1, args.momenta + 1)*np.pi/(1.5*(p.n_r + 1)*p.a))
    N.set_coupling(pair_couplings(p, E_DEUTERON)).run(args.steps)
    e_0, _ = N.threshold(exact, E_DEUTERON)
    Z = N.overlap(N.extended_pairs(N.poles(exact, E_DEUTERON).real + E_DEUTERON + 1.5*OMEGA))/exact.overlap()
    T = np.array([N.amplitude(E, e_0) for E in ENERGIES])
    short = np.array([N.amplitude(E, e_0, n=int(0.8*args.steps)) for E in ENERGIES])
    return dict(k=N.k, E=ENERGIES, T=T, Z=Z, e0=e_0, conv=np.abs(short/T - 1).max((1, 2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--steps", type=int, default=340)
    ap.add_argument("--momenta", type=int, default=4)
    ap.add_argument("--use", type=int, default=4)
    args = ap.parse_args()
    exact = ThreeBody("quartet")
    path = ROOT/f"data/stage12_matrix_{args.a}_{args.l_max}_{args.wall:.0f}_{args.momenta}.npz"
    if not path.exists():
        np.savez(path, **compute(args, exact))
    d = np.load(path)
    m = args.use
    k, Z = d["k"][:m], d["Z"][:m]
    print("k", d["k"].round(4), " Z", d["Z"].round(3), " e_0", float(d["e0"].round(3)))
    for E, T, conv in zip(d["E"], d["T"], d["conv"]):
        T = T[:m, :m]*np.sqrt(np.outer(Z, Z))
        main = on_shell_exchange(k, E, exact, T)
        others = [on_shell(k, E, exact, T), *(on_shell_exchange(k, E, exact, T, x) for x in ((0.3,), (0.1, 0.5)))]
        print(f"E {E:.3g}  exact {exact.k_cot_delta(E):.4f}  lattice {main:.4f}  spread {max(abs(x - main) for x in others):.4f}"
              f"  amplitude {np.abs(T/exact.amputated(k, k, E) - 1).max():.3f}  converged {conv:.0e}")
