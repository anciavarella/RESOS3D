"""Response from strings of the density probe and a circuit that evolves the state between the two operators (rlm3d/sparse_strings.py).

    python scripts/measure_hybrid.py run NX NY NZ C A [--sizes N ...] [--circuits S ...] [--step S]
    python scripts/measure_hybrid.py summary

The box, the interaction, q, and the filling f = A/(C N) are those of measure_operator_split.py. The correlator for the time t is <Psi|Theta(t_1) exp(-i (H - E) s) Theta^dag(-t_1)|Psi> with s = min(t, S) and t_1 = (t - s)/2, up to t = 0.6 MeV^-1. S is one of the values of --circuits.
N = 0 is the reference without strings, in which the correlator is computed with the circuit up to t = S and set to zero later. exp(-i H s) is the Trotter formula with steps of at most --step, Theta(t_1) is evolved with steps of 0.01 MeV^-1 and at most N strings, and |Psi> is the exact ground state. Rows are appended to data/explore_hybrid.csv.

error       largest error of the response, in units of its largest value
first       largest time up to which the error of the correlator is below 5 percent of C(0)
lost        weight that is lost by the truncation at the last t_1
layers      number of Trotter steps of the circuit
phases      number of gates exp(i tau n_m n_m') in the circuit, each of which consists of two CNOT gates and rotations of one qubit
rotations   number of rotations of two modes, N (N - 1)/2 for each component and rotation of all modes. The strings of Z that a mapping to qubits adds are not contained
magnitude   (sum_S |c_S| |S|)^2/C(0) at the last t_1, where |S| is the operator norm. For independent measurements of the terms the number of measurements for a statistical error delta*C(0) is at most of the order (magnitude/delta)^2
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
from rlm3d.sparse_strings import NucleusCircuit, SparseProbe  # noqa: E402

FILE = ROOT/"data/explore_hybrid.csv"
DT = 0.01


def run(args):
    out = ResultsFile(FILE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "step", "S", "size", "eps"])
    shape, N = np.array(args.shape), int(np.prod(args.shape))
    q = 0.79*((shape == shape.max()) & (shape > 1))
    box = OpenBox(args.shape, 2.0, G)
    theta, f = np.diag(box.probe(q)[0]), args.A/(args.C*N)
    Y = NucleusCircuit(box, args.C, args.A//args.C, theta)
    e, w = Y.spectrum()
    Z, C0 = SimpleNamespace(energies=e, weights=w), w.sum()
    print(f"E = {Y.energy:.3f} MeV, {len(Y.psi)} states, f = {f:.3f}", flush=True)
    t = 2*DT*np.arange(round(args.t_max/(2*DT)) + 1)
    exact = np.exp(-1j*np.outer(t, e)) @ w
    for size in args.sizes:
        base = head(args, 1.0, q) | dict(A=args.A, step=args.step, size=size)
        todo = [S for S in args.circuits if not out.has(base | dict(S=S, eps=20))]
        if not todo:
            continue
        start = time.time()
        P = SparseProbe(box, args.C, theta, f, DT, max(size, 1))
        if size == 0:
            P.size = args.C*N
        factors, lost, magnitude = [Y.factors(P)], [0.0], [P.magnitude()]
        for i in range(round((args.t_max - min(todo))/(2*DT)) if size else 0):
            P.step()
            factors.append(Y.factors(P))
            lost.append(P.lost)
            magnitude.append(P.magnitude())
        seconds = time.time() - start
        for S in todo:
            C = []
            for x in t:
                s = min(x, S)
                if size == 0 and x > S + 1e-9:
                    C.append(0.0)
                    continue
                left, right = factors[round((x - s)/(2*DT))]
                C.append(left @ Y.evolve(right, s, max(1, int(np.ceil(s/args.step - 1e-9)))))
            d, last = np.array(C) - exact, round((args.t_max - S)/(2*DT)) if size else 0
            late, layers = np.flatnonzero(np.abs(d) > 0.05*C0), int(np.ceil(S/args.step - 1e-9))
            for eps, error in errors(t, d, Z):
                row = base | dict(S=S, eps=eps, error=f"{error:.4f}", first=round(float(t[late[0] - 1] if len(late) else t[-1]), 3), lost=f"{lost[last]:.4f}", strings=len(P.keys), largest=P.largest, layers=layers,
                                  phases=layers*P.pairs, rotations=(layers + 1)*args.C*N*(N - 1)//2 if layers else 0, magnitude=f"{magnitude[last]**2/C0:.3e}", states=len(Y.psi), seconds=round(seconds, 1))
                out.append(row)
                if eps == 10:
                    print(*(f"{k}={row[k]}" for k in ("box", "C", "A", "size", "S", "error", "first", "lost", "layers", "phases", "magnitude", "seconds")), flush=True)


def summary(args):
    table = {}
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["eps"] == "10":
                table.setdefault((r["box"], r["C"], r["A"], r["step"], r["size"]), []).append(f"{r['S']} ({r['layers']}): {100*float(r['error']):.1f} [{r['first']}]")
    print("box C A step size | time S of the circuit (layers): error in percent at 10 MeV [time with an error below 5 percent]")
    for k, v in table.items():
        print(*k, "|", ", ".join(v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("run")
    p.add_argument("shape", type=int, nargs=3)
    p.add_argument("C", type=int)
    p.add_argument("A", type=int)
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--circuits", type=float, nargs="+", default=[0.0, 0.08, 0.16, 0.24, 0.32, 0.4, 0.6])
    p.add_argument("--step", type=float, default=0.02)
    p.add_argument("--t-max", type=float, default=0.6)
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(run=run, summary=summary)[args.part](args)
