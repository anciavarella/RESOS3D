"""Correlators of two deuterons with S = 2 from the exact state of four nucleons (rlm3d/exact4b.py), only as a reference.

    python scripts/dd_reference.py compute A_FM L_MAX WALL [--steps N] [--spacing D] [--largest RHO] [--operators deuteron]
    python scripts/dd_reference.py analyze A_FM L_MAX WALL [--operators deuteron] [--lattice-mass]
    python scripts/dd_reference.py energies A_FM L_MAX WALL [--operators deuteron]

The operator i creates two pairs at the points x and y with the function phi_0s(R) exp(-(rho - rho_i)^2/(2 w^2)), where R is the center of the pairs, rho
their distance, and w = 0.75 D. The Lanczos coefficients of the full correlator and of the one without the exchange of nucleons are saved in
data/explore_dd_reference_<a>_<l_max>_<wall>.npz. They determine the correlators at all real times and all complex energies.
The part analyze reads this file and appends the threshold, the factor s of the kinetic energy, the overlap Z, and the scattering length and effective range
for several numbers of momenta and degrees of the interpolation to data/explore_dd_reference.csv (rlm3d/dd_estimator.py). The fit uses the energies
0.25, 0.5, 0.75, and 1 MeV with epsilon = 1 MeV. With --operators deuteron every pair at a point is replaced by the wavefunction of the deuteron, and
the files are data/explore_dd_deuteron_<a>_<l_max>_<wall>.npz and data/explore_dd_deuteron.csv.
With --lattice-mass the mass in the momentum of the energy, in the amplitude, and in the interpolation is divided by s, and the table has the ending _mass.
The part energies prints the norms of the sources without the exchange of nucleons, relative to those of the functions of the distance, and the lowest
energies in the space of the sources (MeV above the threshold) together with those of the continuum in the same space.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, M_N, Params  # noqa: E402
from rlm3d.dd_estimator import STEP, Correlators, effective_range, k_cot_delta, project, run, threshold  # noqa: E402
from rlm3d.exact4b import TwoDeuterons  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

OMEGA = 1.0
ENERGIES = np.array([0.25, 0.5, 0.75, 1.0]) + 1j
K_MAX = 0.5       # fm^-1, the largest momentum of the interpolation
NAMES = {"point": "explore_dd_reference", "deuteron": "explore_dd_deuteron"}
FIELDS = ["a_fm", "l_max", "wall_fm", "length_fm", "e_0_mev", "s", "Z", "momenta", "k_max", "degree", "a_dd_fm", "r_dd_fm"]


def compute(args, path):
    t = time.time()
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=OMEGA, c_s=0, c_t=0, n_nucleons=4)
    T = TwoDeuterons(p, pair_couplings(p, E_DEUTERON))
    centers = np.arange(0, args.largest + 1e-9, args.spacing)
    out = run(T, centers, 0.75*args.spacing, args.steps, args.operators)
    np.savez(path, **out, omega=OMEGA, a=args.a, l_max=args.l_max, wall=args.wall)
    print(path.name, "amplitudes", T.dim, "sources", len(centers), "seconds", round(time.time() - t))


def analyze(args, path):
    key = [f"{args.a:g}", str(args.l_max), f"{args.wall:g}"]
    TABLE = ROOT/f"data/{NAMES[args.operators]}{'_mass' if args.lattice_mass else ''}.csv"
    new = not TABLE.exists()
    if not new and any(row[:3] == key for row in csv.reader(TABLE.open())):
        sys.exit(f"{TABLE.name} contains this size")
    data = np.load(path)
    C = Correlators(data)
    n = C.parts["full"][0][1].size
    print("change without the last 50 steps", max(np.abs(C(E, n - 50)[0] - C(E)[0]).max()/np.abs(C(E)[0]).max() for E in ENERGIES))
    rows = []
    for length in (0.85*C.largest, C.largest):
        e_0, s, Z = threshold(C, C.g, length)
        mass = M_N/s if args.lattice_mass else M_N
        for m in (3, 4, 5):
            k = np.arange(1, m + 1)*np.pi/(2*(args.wall + args.a))
            for degree in range(1, m if k[-1] < K_MAX else 0):
                a, r = effective_range(ENERGIES, np.array([k_cot_delta(C, C.g, k, E, e_0, Z, degree, mass) for E in ENERGIES]), mass)
                rows.append(key + [f"{x:.6g}" for x in (length, e_0, s, Z, m, k[-1], degree, a, r)])
                print(*rows[-1])
    with TABLE.open("a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows(([FIELDS] if new else []) + rows)


def energies(path):
    C = Correlators(np.load(path))
    N, H = [], []
    for norm, alpha, beta, left in C.parts["disc"]:         # the first two moments of H for the source and all sinks
        N.append(norm*left[0])
        H.append(norm*(alpha[0]*left[0] + beta[0]*left[1]) - C.offset*norm*left[0])
    dg = np.gradient(C.g, STEP, axis=1)
    G, K = np.array([project(C.g, x) for x in C.g]), HBARC**2/(2*M_N)*np.array([project(dg, x) for x in dg])
    print("norms", (np.diag(N)/np.diag(G)).round(3))
    for name, (A, B) in dict(lattice=(np.array(H), np.array(N)), continuum=(K, G)).items():
        print(name, eigh((A + A.T)/2, (B + B.T)/2, eigvals_only=True)[:4].round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["compute", "analyze", "energies"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--spacing", type=float, default=2.5)
    ap.add_argument("--largest", type=float, default=20.0)
    ap.add_argument("--operators", choices=list(NAMES), default="point")
    ap.add_argument("--lattice-mass", action="store_true")
    args = ap.parse_args()
    path = ROOT/f"data/{NAMES[args.operators]}_{args.a:g}_{args.l_max}_{args.wall:g}.npz"
    if args.part == "energies":
        energies(path)
        sys.exit()
    if args.part == "analyze":
        analyze(args, path)
        sys.exit()
    if path.exists():
        sys.exit(f"{path} exists")
    compute(args, path)
