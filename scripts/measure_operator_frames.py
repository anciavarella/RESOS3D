"""Number of strings of the evolved probe for creation and annihilation operators that depend on the time (MovingOperators in rlm3d/operator_split.py).

    python scripts/measure_operator_frames.py NX NY NZ C A [--times T ...] [--steps N]

The box, the interaction, q, and the filling f = A/(C N) are those of measure_operator_split.py. Rows are appended to data/explore_operator_frames.csv for the operators

    none       c_x
    rotated    rotation K of the operators, optimized for each time
    half       phases from the interaction with tau = t/2, without an optimization
    dressed    phases with tau optimized
    both       K and tau optimized

strings_2, strings_4, bond_2   as in measure_operator_growth.py
split_100, split_1000, ...     error of C(2 t) in units of C(0) for the divided time, if the largest 100, 1000, ... strings of Theta(t) are kept
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_operator_growth import build, head  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.operator_growth import needed, schmidt  # noqa: E402
from rlm3d.operator_split import MovingOperators, SplitCorrelator  # noqa: E402

FILE = ROOT/"data/explore_operator_frames.csv"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("shape", type=int, nargs=3)
    ap.add_argument("C", type=int)
    ap.add_argument("A", type=int)
    ap.add_argument("--times", type=float, nargs="+", default=[0.025, 0.05, 0.075, 0.1, 0.15, 0.2])
    ap.add_argument("--steps", type=int, default=25)
    args = ap.parse_args()
    out = ResultsFile(FILE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "t", "operators"])
    X, half, q = build(args, 1.0)
    f, C, N = args.A/(args.C*X.N), args.C, X.N
    Y, Z, zero = MovingOperators(X, f), SplitCorrelator(X, args.A, f), np.zeros((N, N))
    back = np.eye(X.S.D)[Z.block]                       # the elements between states of A nucleons
    last = zero, zero, 0.0
    for t in args.times:
        base = head(args, 1.0, q) | dict(A=args.A, t=t)
        if out.has(base | dict(operators="both")):
            continue
        E, start = X.elements(t), time.time()
        K_r = Y.optimize(E, [(last[0], 0.0), (X.box.h*t, 0.0)], dress=False, steps=args.steps)[0]
        tau = Y.optimize(E, [(zero, t/2)], rotate=False, steps=args.steps)[1]
        K_b, tau_b = Y.optimize(E, [(last[1], t/2), (K_r, t/2)], steps=args.steps)
        last = K_r, K_b, tau_b
        want = np.sum(Z.weights*np.exp(-2j*Z.energies*t))
        for name, K, s in (("none", None, 0.0), ("rotated", K_r, 0.0), ("half", None, t/2), ("dressed", None, tau), ("both", K_b, tau_b)):
            c = Y.coefficients(E, K, s)
            order, p = np.sort(np.abs(c).ravel())[::-1], np.abs(c.ravel())**2
            check = abs(Z.split(Z.matrix(Y.elements(c, K, s), back)) - want)/Z.weights.sum()
            assert check < 1e-8, check
            row = base | dict(operators=name, tau=round(s, 5), strings_2=needed(p, 1e-2), strings_4=needed(p, 1e-4), strings_total=p.size, bond_2=needed(schmidt(X.blocks(sites=half), c), 1e-2))
            for k in (100, 1000, 10000):
                kept = np.where(np.abs(c) >= order[min(k, len(order)) - 1]*(1 - 1e-10), c, 0)
                row[f"split_{k}"] = f"{abs(Z.split(Z.matrix(Y.elements(kept, K, s), back)) - want)/Z.weights.sum():.4f}"
            row["seconds"] = round(time.time() - start, 1)
            out.append(row)
            print(*(f"{a}={b}" for a, b in row.items() if a not in ("g_0", "g_1", "scale", "q")), flush=True)
