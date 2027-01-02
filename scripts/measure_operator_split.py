"""Error of the response for truncated expansions of the evolved probe with the time divided between the two operators and with a one-body evolution removed (rlm3d/operator_split.py).

    python scripts/measure_operator_split.py run NX NY NZ C A [--frames FRAME ...] [--forms FORM ...] [--dt DT]
    python scripts/measure_operator_split.py state NX NY NZ C A [--other S ...]
    python scripts/measure_operator_split.py summary

The box, the interaction, q, the filling f = A/(C N), the last time 0.6 MeV^-1, and the error are those of the part truncate of measure_operator_growth.py.

The part run appends to data/explore_operator_split.csv. form is direct for <Psi|Theta(t) Theta^dag|Psi> and split for <Psi|Theta(t/2) Theta^dag(-t/2)|Psi>, frame is the one-body evolution that is removed (none, hopping, field), kind is strings or bond, and
size is the number of strings or of terms at the cut of the sites that are kept in each operator at every time.

The part state appends to data/explore_operator_split_state.csv. It gives the error of both forms for the exact Theta(t) if |Psi> is the ground state for the interaction times the factor other, which is not an eigenstate of H.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_operator_growth import build, head  # noqa: E402
from measure_truncation import W  # noqa: E402
from rlm3d.alpha_cubic import averaged_response  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.operator_split import FRAMES, SplitCorrelator, Truncation, frame_hamiltonian  # noqa: E402

FILE, STATE = ROOT/"data/explore_operator_split.csv", ROOT/"data/explore_operator_split_state.csv"


def errors(times, d, Y):
    """The largest error of the response for the error d of the correlator, for each average."""
    for eps in (5, 10, 20):
        S = averaged_response(Y.energies, Y.weights, W, eps)
        y = np.exp(1j*np.outer(W + 1j*eps, times))*d
        yield eps, np.abs(((y[:, 1:] + y[:, :-1]).sum(axis=1)/2*(times[1] - times[0])).real/np.pi).max()/S.max()


def run(args):
    out = ResultsFile(FILE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "f", "form", "frame", "kind", "size", "eps"])
    X, half, q = build(args, 1.0)
    f = args.A/(args.C*X.N)
    base, Y = head(args, 1.0, q) | dict(A=args.A, f=round(f, 4)), SplitCorrelator(X, args.A, f)
    times, sizes = np.arange(0, args.t_max + 1e-9, args.dt), [int(round(x)) for x in 10**np.arange(1, 6.01, 0.5)]
    exact = np.exp(-1j*np.outer(times, Y.energies)) @ Y.weights
    for frame in args.frames:
        h = frame_hamiltonian(X, frame, f)
        for form in args.forms:
            if out.has(base | dict(form=form, frame=frame, kind="bond", size=10, eps=20)):
                continue
            found = {}
            for t in times:
                c, back = Y.coefficients(t if form == "direct" else t/2, h)
                T = Truncation(X, c, half)
                for kind in ("strings", "bond"):
                    for k in sizes:
                        kept = T.keep(kind, k)
                        if kept is not None:
                            O = Y.matrix(kept, back)
                            found.setdefault((kind, k), []).append(Y.direct(O) if form == "direct" else Y.split(O))
                print(f"{frame} {form} t={t:.2f}", flush=True)
            for (kind, k), x in found.items():
                d = np.array(x) - exact
                for eps, error in errors(times, d, Y):
                    row = base | dict(form=form, frame=frame, kind=kind, size=k, eps=eps, error=f"{error:.5f}", largest=f"{np.abs(d).max()/Y.weights.sum():.5f}", t_max=args.t_max, dt=args.dt)
                    if not out.has(row):
                        out.append(row)


def state(args):
    out = ResultsFile(STATE, ["box", "C", "g_0", "g_1", "scale", "q", "A", "other", "form", "eps"])
    X, _, q = build(args, 1.0)
    f, times = args.A/(args.C*X.N), np.arange(0, args.t_max + 1e-9, args.dt)
    reference = SplitCorrelator(X, args.A, f)
    exact = np.exp(-1j*np.outer(times, reference.energies)) @ reference.weights
    for other in args.other:
        V, X.V = X.V, other*X.V
        psi = X.solve((args.A//args.C,)*args.C)[1][:, 0]
        X.V = V
        Y = SplitCorrelator(X, args.A, f, psi)
        E, U, _ = X.solve((args.A//args.C,)*args.C)
        a, chi = U.T @ psi, U.T @ Y.chi
        O = np.asarray(U.T @ ((X.solve((args.A//args.C,)*args.C)[2] @ X.theta)[:, None]*U))
        for form in ("direct", "split"):
            C = []
            for t in times:
                s = t if form == "direct" else t/2
                P = np.exp(1j*E*s)[:, None]*O*np.exp(-1j*E*s)
                left = a @ P
                right = P.conj() @ a
                C.append(left @ chi if form == "direct" else left @ right - (left @ a)*(a @ right))
            for eps, error in errors(times, np.array(C) - exact, reference):
                row = head(args, 1.0, q) | dict(A=args.A, other=other, form=form, eps=eps, overlap=f"{abs(psi @ reference.psi):.5f}", error=f"{error:.5f}")
                if not out.has(row):
                    out.append(row)
                if eps == 10:
                    print(row, flush=True)


def summary(args):
    table = {}
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["eps"] == "10":
                table.setdefault((r["box"], r["C"], r["A"], r["kind"], r["form"], r["frame"]), {})[int(r["size"])] = 100*float(r["error"])
    print("box C A kind form frame: size (error in percent at 10 MeV)")
    for k, x in sorted(table.items()):
        print(*k, ":", ", ".join(f"{a} ({b:.1f})" for a, b in x.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("run", "state"):
        p = sub.add_parser(name)
        p.add_argument("shape", type=int, nargs=3)
        p.add_argument("C", type=int)
        p.add_argument("A", type=int)
        p.add_argument("--t-max", type=float, default=0.6)
        p.add_argument("--dt", type=float, default=0.02)
    sub.choices["run"].add_argument("--frames", nargs="+", default=list(FRAMES), choices=FRAMES)
    sub.choices["run"].add_argument("--forms", nargs="+", default=["direct", "split"], choices=("direct", "split"))
    sub.choices["state"].add_argument("--other", type=float, nargs="+", default=[0.9, 0.8, 0.6])
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(run=run, state=state, summary=summary)[args.part](args)
