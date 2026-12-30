"""Number of strings of the evolved probe for operators that are transformed by several layers of rotations and phases (rlm3d/operator_layers.py).

    python scripts/measure_operator_layers.py NX NY NZ C A [--layers L ...] [--times T ...] [--steps N]

The box, the interaction, q, and the filling f = A/(C N) are those of measure_operator_split.py. Rows are appended to data/explore_operator_layers.csv.

circuit     none for the strings of c_x, trotter for the symmetric Trotter formula with the given number of layers, and optimized for the parameters with the smallest sum of the magnitudes of the coefficients
start       the start from which this minimum was found (trotter, half for the Trotter formula for t/2, fewer for the circuit with one layer less and an additional layer without an effect, earlier for the parameters of the previous time)
phase       sum of tau_l divided by t
strings_2, strings_4, bond_2   as in measure_operator_growth.py
split_100, split_1000, ...     as in measure_operator_frames.py
"""
import argparse
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):        # several boxes are run at the same time
    os.environ.setdefault(name, "1")
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_operator_growth import build, head  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.operator_growth import needed, schmidt  # noqa: E402
from rlm3d.operator_layers import LayeredOperators  # noqa: E402
from rlm3d.operator_split import SplitCorrelator  # noqa: E402

FILE = ROOT/"data/explore_operator_layers.csv"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("shape", type=int, nargs=3)
    ap.add_argument("C", type=int)
    ap.add_argument("A", type=int)
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--times", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()
    out = ResultsFile(FILE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "t", "circuit", "layers"])
    X, half, q = build(args, 1.0)
    f = args.A/(args.C*X.N)
    Y, Z, back = LayeredOperators(X, f), SplitCorrelator(X, args.A, f), np.eye(X.S.D)
    back, last, zero = back[Z.block], {}, np.zeros((X.N, X.N), complex)
    for t in args.times:
        base = head(args, 1.0, q) | dict(A=args.A, t=t)
        if out.has(base | dict(circuit="optimized", layers=args.layers[-1])):
            continue
        E, want = X.elements(t), np.sum(Z.weights*np.exp(-2j*Z.energies*t))

        def record(circuit, layers, c, K, tau, start="", seconds=0.0):
            order, p = np.sort(np.abs(c).ravel())[::-1], np.abs(c.ravel())**2
            inverse = (lambda x: Y.undo(x, K, tau)) if K else Y.elements
            check = abs(Z.split(Z.matrix(inverse(c), back)) - want)/Z.weights.sum()
            assert check < 1e-7, check
            row = base | dict(circuit=circuit, layers=layers, start=start, phase=round(float(np.sum(tau))/t, 3), size=f"{np.log(np.abs(c).sum()):.4f}", strings_2=needed(p, 1e-2), strings_4=needed(p, 1e-4), strings_total=p.size,
                              bond_2=needed(schmidt(X.blocks(sites=half), c), 1e-2))
            for k in (100, 1000, 10000):
                kept = np.where(np.abs(c) >= order[min(k, len(order)) - 1]*(1 - 1e-10), c, 0)
                row[f"split_{k}"] = f"{abs(Z.split(Z.matrix(inverse(kept), back)) - want)/Z.weights.sum():.4f}"
            row["seconds"] = round(seconds, 1)
            if not out.has(row):
                out.append(row)
            print(*(f"{a}={b}" for a, b in row.items() if a not in ("g_0", "g_1", "scale", "q", "C", "strings_total")), flush=True)
        record("none", 0, Y.coefficients(E), [], [])
        previous = None
        for L in args.layers:
            begin, full, part = time.time(), Y.trotter(t, L), Y.trotter(t/2, L)
            record("trotter", L, Y.layer_coefficients(E, *full), *full)
            starts = dict(trotter=full, half=part)
            if previous is not None and len(previous[1]) == L - 1:
                starts["fewer"] = previous[0] + [zero], np.append(previous[1], 0.0)
            if L in last:
                starts["earlier"] = last[L]
            found = {k: Y.optimize_layers(E, [s], args.steps) for k, s in starts.items()}
            name = min(found, key=lambda k: found[k][2])
            previous = last[L] = found[name][:2]
            record("optimized", L, Y.layer_coefficients(E, *previous), *previous, name, time.time() - begin)
