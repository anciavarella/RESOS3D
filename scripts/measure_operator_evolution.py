"""Evolution of the probe with a limited number of strings of operators that are transformed by layers which are determined during the evolution (LayeredEvolution in rlm3d/operator_layers.py).

    python scripts/measure_operator_evolution.py run NX NY NZ C A [--sizes N ...] [--forms KIND:LAYERS ...] [--dt DT] [--t-max T]
    python scripts/measure_operator_evolution.py summary

The box, the interaction, q, and the filling f = A/(C N) are those of measure_operator_split.py. The correlator is that of the exact ground state, and the exact Theta(t) is not used. Rows are appended to data/explore_operator_evolution.csv, and the correlators are saved in
data/explore_operator_evolution_*.npz.

error_direct    largest error of the response from <Psi|Theta(t) Theta^dag|Psi> with the last time T, in units of the largest value
error_divided   the same for the divided time, with the last time 2 T
direct_5, divided_5   largest times of the correlator up to which its error is below 5 percent of C(0)
lost            weight that is lost by the truncation up to T, which is known without a reference
"""
import argparse
import csv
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
from measure_operator_split import errors  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.operator_layers import LayeredEvolution, LayeredOperators  # noqa: E402
from rlm3d.operator_split import SplitCorrelator  # noqa: E402

FILE = ROOT/"data/explore_operator_evolution.csv"


def run(args):
    out = ResultsFile(FILE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "dt", "T", "kind", "layers", "size", "eps"])
    X, _, q = build(args, 1.0)
    f = args.A/(args.C*X.N)
    Y, Z = LayeredOperators(X, f), SplitCorrelator(X, args.A, f)
    back = np.eye(X.S.D)[Z.block]
    steps, C0 = round(args.t_max/args.dt), Z.weights.sum()
    t = args.dt*np.arange(steps + 1)
    exact = lambda s: np.exp(-1j*np.outer(s, Z.energies)) @ Z.weights
    for size in args.sizes:
        for form in args.forms:
            kind, layers = form.split(":")
            base = head(args, 1.0, q) | dict(A=args.A, dt=args.dt, T=args.t_max, kind=kind, layers=int(layers), size=size)
            if out.has(base | dict(eps=20)):
                continue
            start, P, direct, divided, lost = time.time(), LayeredEvolution(Y, args.dt, size, int(layers), kind, args.steps), [], [], []
            for i in range(steps + 1):
                if i:
                    P.step()
                O = Z.matrix(P.operator(), back)
                direct.append(Z.direct(O))
                divided.append(Z.split(O))
                lost.append(P.lost)
            direct, divided, first = np.array(direct), np.array(divided), {}
            for name, times, C in (("direct", t, direct), ("divided", 2*t, divided)):
                late = np.flatnonzero(np.abs(C - exact(times)) > 0.05*C0)
                first[name] = round(float(times[late[0] - 1] if len(late) else times[-1]), 3)
            a, b = (dict(errors(s, C - exact(s), Z)) for s, C in ((t, direct), (2*t, divided)))
            seconds = round(time.time() - start, 1)
            for eps in (5, 10, 20):
                out.append(base | dict(eps=eps, error_direct=f"{a[eps]:.4f}", error_divided=f"{b[eps]:.4f}", direct_5=first["direct"], divided_5=first["divided"], lost=f"{lost[-1]:.4f}", strings_total=X.S.D**X.C, steps=args.steps, seconds=seconds))
            file = FILE.with_name(f"{FILE.stem}_{base['box']}_C{args.C}_A{args.A}_{kind}{layers}_n{size}.npz")
            if not file.exists():
                save_new(file, t=t, direct=direct, divided=divided, lost=np.array(lost), exact_direct=exact(t), exact_divided=exact(2*t))
            print(f"{base['box']} A={args.A} size={size} {form}: error at 10 MeV direct {a[10]:.4f} divided {b[10]:.4f}, 5 percent up to {first['direct']} and {first['divided']}, lost {lost[-1]:.4f}, {seconds} s", flush=True)


def summary(args):
    table = {}
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["eps"] == "10":
                table.setdefault((r["box"], r["C"], r["A"], r["T"], r["size"]), []).append(f"{r['kind']}:{r['layers']} {100*float(r['error_direct']):.1f}/{100*float(r['error_divided']):.1f} ({r['direct_5']}/{r['divided_5']}, {r['lost']})")
    print("box C A T size: form error direct/divided in percent at 10 MeV (times with an error below 5 percent, lost weight)")
    for k, v in table.items():
        print(*k, ":", ", ".join(v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("run")
    p.add_argument("shape", type=int, nargs=3)
    p.add_argument("C", type=int)
    p.add_argument("A", type=int)
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000])
    p.add_argument("--forms", nargs="+", default=["none:0", "fixed:1", "optimized:1", "fixed:2", "optimized:2", "fixed:3", "optimized:3"])
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--t-max", type=float, default=0.3)
    p.add_argument("--steps", type=int, default=15)
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(run=run, summary=summary)[args.part](args)
