"""Response from the classical evolution of dressed strings (rlm3d/sparse_strings.py).

    python scripts/measure_dressed_strings.py run NX NY NZ C A [--sizes N ...] [--dressing S ...]
    python scripts/measure_dressed_strings.py summary

The box, the interaction, q, and the filling f = A/(C N) are those of measure_operator_split.py. The correlator for the time t is <Psi|Theta(t/2) Theta^dag(-t/2)|Psi> up to t = 0.6 MeV^-1. Theta(t/2) is evolved with steps of 0.01 MeV^-1 and at most N strings up to t/2 - s and then expanded in the strings that are
dressed for the time s = min(t/2, S). S = 0 is the evolution without a dressing. |Psi> is the exact ground state, and D and R are applied to all occupation states. Rows are appended to data/explore_dressed_strings.csv.

error     largest error of the response, in units of its largest value
first     largest time up to which the error of the correlator is below 5 percent of C(0)
mean      mean magnitude of the error of the correlator for all times, in units of C(0)
cost      mean of spread^(number of c and c^dag plus 2 times the number of n - f) with the weights |c_S| at the last time, which is the factor by which the rotation increases the sum of the magnitudes
"""
import argparse
import csv
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_operator_growth import G, head  # noqa: E402
from measure_operator_split import errors  # noqa: E402
from rlm3d.exact_box import OpenBox  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.sparse_strings import NucleusCircuit, SparseProbe, spread  # noqa: E402

FILE = ROOT/"data/explore_dressed_strings.csv"
DT = 0.01


def cost(P, s, h):
    letters = [((P.keys >> np.uint64(2*m)) & np.uint64(3)).astype(int) for m in range(P.C*P.N)]
    power = sum((x >= 2) + 2*(x == 1) for x in letters)
    return float(np.average(spread(h, s)**power, weights=np.abs(P.values)))


def run(args):
    out = ResultsFile(FILE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "S", "size", "eps"])
    shape, N = np.array(args.shape), int(np.prod(args.shape))
    q = 0.79*((shape == shape.max()) & (shape > 1))
    box = OpenBox(args.shape, 2.0, G)
    theta, f = np.diag(box.probe(q)[0]), args.A/(args.C*N)
    Y = NucleusCircuit(box, args.C, args.A//args.C, theta)
    e, w = Y.spectrum()
    Z, C0, steps = SimpleNamespace(energies=e, weights=w), w.sum(), round(args.t_max/(2*DT))
    t = 2*DT*np.arange(steps + 1)
    exact = np.exp(-1j*np.outer(t, e)) @ w
    for size in args.sizes:
        base = head(args, 1.0, q) | dict(A=args.A, size=size)
        todo = [S for S in args.dressing if not out.has(base | dict(S=S, eps=20))]
        if not todo:
            continue
        start, P, C, price = time.time(), SparseProbe(box, args.C, theta, f, DT, size), {S: np.zeros(steps + 1, complex) for S in todo}, {}
        for i in range(steps + 1):                                          # Theta(i DT) is used for the time i DT + s
            if i:
                P.step()
            for S in todo:
                k = round(S/DT)
                for j in ([i + k] if i else range(k + 1)):                  # for t/2 <= S the operator is Theta and s = t/2
                    if j <= steps:
                        s = min(j*DT, S)
                        O = P.dressed(s) if s and i else P
                        left, right = Y.dressed_factors(O, s)
                        C[S][j] = left @ right
                        price[S] = cost(O, s, box.h) if s else 1.0
        seconds = time.time() - start
        for S in todo:
            d = C[S] - exact
            late = np.flatnonzero(np.abs(d) > 0.05*C0)
            for eps, error in errors(t, d, Z):
                row = base | dict(S=S, eps=eps, error=f"{error:.4f}", first=round(float(t[late[0] - 1] if len(late) else t[-1]), 3), mean=f"{np.abs(d).mean()/C0:.4f}", cost=f"{price[S]:.2f}", states=len(Y.psi), seconds=round(seconds, 1))
                out.append(row)
                if eps == 10:
                    print(*(f"{k}={row[k]}" for k in ("box", "C", "A", "size", "S", "error", "first", "mean", "cost", "seconds")), flush=True)


def summary(args):
    table = {}
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            table.setdefault((r["box"], r["C"], r["A"], r["size"]), {}).setdefault(r["S"], []).append(r)
    print("box C A size | S: error in percent at 5, 10, and 20 MeV [mean error of the correlator in percent, cost]")
    for k, v in table.items():
        print(*k, "|", ", ".join(f"{S}: {' '.join(f'''{100*float(r['error']):.1f}''' for r in x)} [{100*float(x[0]['mean']):.1f}, {x[0]['cost']}]" for S, x in v.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("run")
    p.add_argument("shape", type=int, nargs=3)
    p.add_argument("C", type=int)
    p.add_argument("A", type=int)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--dressing", type=float, nargs="+", default=[0.0, 0.02, 0.03, 0.04, 0.06])
    p.add_argument("--t-max", type=float, default=0.6)
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(run=run, summary=summary)[args.part](args)
