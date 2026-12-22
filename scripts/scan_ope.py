"""One pion exchange with the exact reference (Stage 7), compared with the solution in the continuum.

    python scripts/scan_ope.py CHANNEL SET [--tuning forward|tau]

CHANNEL is 1S0 or 3S1 and SET is a, l_max, r_0, omega, wall, or joint (a and l_max together). The other parameters are those of BASE. The
results are appended to data/stage7_ope_<channel>.csv, and items that are in the file are skipped.
Every item contains both estimators (rlm3d/ope_estimator.py) for eps = 1, 2, and 4 MeV. No operator is
truncated, and the evolution time is infinite. The column krylov is the relative change of the resolvent in
the last iteration.

The columns pk are the S wave element of p K^-1 in fm^-1, extrapolated to eps = 0 with real_axis. The
columns dist are |p K^-1 - p K^-1(continuum)| at E + i eps, which contains no extrapolation.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.continuum import p_k_inverse, phase_shifts  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.ope_estimator import OpeReference, real_axis  # noqa: E402

BASE = dict(a=0.6, wall=24.0, l_max=12, omega=4.0, r_0=1.2)
SETS = dict(a=[1.0, 0.75, 0.6, 0.5], l_max=[4, 8, 12, 16], r_0=[1.0, 1.1, 1.2], omega=[2.0, 4.0, 8.0],
            wall=[15.0, 18.0, 24.0, 30.0], joint=[(0.75, 16), (0.6, 20), (0.5, 24)])
ENERGIES = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
EPS = [1.0, 2.0, 4.0]


def compute(item):
    p = Params(a=item["a"], n_r=round(item["wall"]/item["a"]), l_max=item["l_max"], omega=item["omega"],
               c_s=0, c_t=0, r_0=item["r_0"])
    R = OpeReference(p, item["channel"], tuning=item["tuning"],
                     test=[e + 1j*x for e in (1, 10, 20) for x in (1, 4)])
    c, waves = R.continuum, R.continuum.waves
    bound = c.bound_state()
    rows = []
    for eps in EPS:
        for E in ENERGIES:
            z = E + 1j*eps
            exact = c.p_cot_delta(z)
            row = dict(item, eps=eps, E=E, bound=round(R.bound_state(), 5),
                       bound_exact="" if bound is None else round(bound, 5),
                       krylov=f"{R.resolvent.change:.0e}", c_1=round(R.c[0], 3),
                       pk_exact=round(real_axis(exact, z, waves)[0, 0], 5))
            true = phase_shifts(c.p_cot_delta(E), E)
            for name, x in zip(("delta0", "delta2", "mix"), true + (0.0,)*(3 - len(true))):
                row[name + "_exact"] = round(float(x), 3)
            for est in ("full", "point"):
                x = p_k_inverse(R.amplitude(z, est), z)
                y = real_axis(x, z, waves)
                row[f"pk_{est}"] = round(y[0, 0], 5)
                row[f"dist_{est}"] = round(float(abs((x - exact)[0, 0])), 5)
                got = phase_shifts(y, E)
                for name, v in zip(("delta0", "delta2", "mix"), got + (0.0,)*(3 - len(got))):
                    row[f"{name}_{est}"] = round(float(v), 3)
            rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("channel", choices=["1S0", "3S1"])
    ap.add_argument("set", choices=list(SETS))
    ap.add_argument("--tuning", default="forward", choices=["forward", "tau"])
    args = ap.parse_args()
    keys = ["channel", "tuning"] + list(BASE)
    for value in SETS[args.set]:
        item = dict(channel=args.channel, tuning=args.tuning, **dict(BASE, **(
            dict(zip(("a", "l_max"), value)) if args.set == "joint" else {args.set: value})))
        out = ResultsFile(ROOT/f"data/stage7_ope_{args.channel}.csv", keys)
        if out.has(item):
            continue
        start = time.time()
        rows = compute(item)
        for row in rows:
            out.append(row)
        print(item, f"{time.time() - start:.0f} s", flush=True)
