"""Phase shifts with one pion exchange with and without the excited states of the center of mass (Stage 9).

    python scripts/ope_results.py CHANNEL [--a A] [--l-max L] [--omega W] [--r-0 R] [--wall W] [--eps E]

The defaults are the settled parameters of the exact reference. The rows for the energies ENERGIES are
appended to data/stage9_ope_<channel>.csv, and an item that is in the file is skipped. No operator is
truncated, and the evolution time is infinite.

single   the full estimator with the sources in the 0s state (settled form)
coupled  the 0s part of p K^-1 from the matrix of amplitudes that contains the states 1s and 0d
kmatrix  as coupled, with the 0s part of K in place of the 0s part of K^-1

dist is |p K^-1 - p K^-1(continuum)| for the S wave at E + i eps. im is the imaginary part of the S wave
element minus that of the continuum. The angles are extrapolated to eps = 0 with real_axis, in degrees.
mix_1s and mix_0d are |T(0s S -> N S)/T(0s S -> 0s S)|, and for 1S0 the state 0d has a relative D wave.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.cm_mixing import Mixing  # noqa: E402
from rlm3d.continuum import phase_shifts  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.ope_estimator import OpeReference, real_axis  # noqa: E402

ENERGIES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
NAMES = ("single", "coupled", "kmatrix")


def angles(pk, E, tag):
    x = [float(v) for v in phase_shifts(pk, E)]
    x += [0.0]*(3 - len(x))
    return {f"{n}_{tag}": round(v, 3) for n, v in zip(("delta0", "delta2", "mix"), x)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("channel", choices=["1S0", "3S1"])
    for name, value in dict(a=0.6, omega=4.0, r_0=1.2, wall=24.0, eps=2.0).items():
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    ap.add_argument("--l-max", type=int, default=16)
    args = ap.parse_args()
    item = dict(channel=args.channel, a=args.a, wall=args.wall, l_max=args.l_max, omega=args.omega,
                r_0=args.r_0, eps=args.eps)
    out = ResultsFile(ROOT/f"data/stage9_ope_{args.channel}.csv", list(item))
    if out.has(item):
        sys.exit()
    start = time.time()
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=args.omega, c_s=0, c_t=0,
               r_0=args.r_0)
    R = OpeReference(p, args.channel, tuning="forward")
    M = Mixing(R)
    c, bound, rows = R.continuum, R.continuum.bound_state(), []
    n1, n2 = (1, 2) if args.channel == "1S0" else (2, 4)
    for E in ENERGIES:
        z = E + 1j*args.eps
        T, _ = M.amplitude(z)
        exact = c.p_cot_delta(z)
        row = dict(item, E=E, bound=round(R.bound_state(), 5),
                   bound_exact="" if bound is None else round(bound, 5), krylov=f"{M.resolvent.change:.0e}",
                   mix_1s=round(abs(T[0, n1]/T[0, 0]), 4), mix_0d=round(abs(T[0, n2]/T[0, 0]), 4))
        row.update(angles(c.p_cot_delta(E), E, "exact"))
        for name, x in zip(NAMES, M.p_k_inverse(z)):
            row[f"dist_{name}"] = round(float(abs((x - exact)[0, 0])), 5)
            row[f"im_{name}"] = round(float((x - exact)[0, 0].imag), 5)
            row.update(angles(real_axis(x, z, c.waves), E, name))
        rows.append(row)
    for row in rows:
        out.append(row)
    print(item, f"size {M.resolvent.size} {time.time() - start:.0f} s")
    for r in rows[::3]:
        print(r["E"], *[r[f"dist_{n}"] for n in NAMES], r["mix_1s"], r["mix_0d"])
