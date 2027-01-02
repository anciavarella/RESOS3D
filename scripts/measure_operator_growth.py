"""Growth of the evolved density probe Theta(t) in the space of operators, and the error of the response for the best truncations of Theta(t) (rlm3d/operator_growth.py).

    python scripts/measure_operator_growth.py growth NX NY NZ C [--scale S ...] [--f F ...] [--times T ...]
    python scripts/measure_operator_growth.py truncate NX NY NZ C A [--scale S ...] [--f F]
    python scripts/measure_operator_growth.py summary

C is the number of components, 4 for nucleons and 2 for neutrons. The box has walls, the interaction is that of measure_projection.py times the factor scale, and q = 0.79 fm^-1 along each direction with more than one site and with the largest number of sites.

The part growth appends to data/explore_operator_growth.csv. The part of Theta(t) that is proportional to 1 is removed, and all weights are parts of the norm for the filling f.

rank_1 ... rank_4, rank_5+   weight of the strings of each rank
strings_2, strings_4         number of strings that are required for an omitted weight of 1e-2 and 1e-4, and total number of strings
bond_2, bond_4, entropy      number of terms for the same omitted weights and operator entanglement for the cut into two halves of the sites, and largest possible number of terms (bond_max)
component_2, component_S     number of terms for an omitted weight of 1e-2 and the entanglement for the cut into the two halves of the components

The part truncate appends to data/explore_operator_truncation.csv. At every time the exact Theta(t) is replaced by its size largest strings (kind strings), by its strings up to the rank size (kind rank), or by the size largest terms for the cut of the sites
(kind bond), for the filling f = A/(C N) of the nucleus. The error is the largest one of the response of the ground state of A nucleons in units of its largest value, with the last time 0.6 MeV^-1. The truncation is the best one for the norm and is not
an evolution, in which the errors of all steps are added.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_truncation import W  # noqa: E402
from rlm3d.alpha_cubic import averaged_response  # noqa: E402
from rlm3d.exact_box import OpenBox  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.operator_growth import OperatorGrowth, entropy, needed, schmidt, traceless  # noqa: E402

GROWTH, TRUNCATION = ROOT/"data/explore_operator_growth.csv", ROOT/"data/explore_operator_truncation.csv"
G = (20.0, -15.654)


def build(args, scale):
    """The operator, and the half of the sites with the smallest coordinates in the order of the longest direction."""
    shape = np.array(args.shape)
    q = 0.79*((shape == shape.max()) & (shape > 1))
    box = OpenBox(args.shape, 2.0, G)
    axis = int(np.argmax(shape))
    order = np.lexsort([*(box.x[:, i] for i in range(3) if i != axis), box.x[:, axis]])
    return OperatorGrowth(box, args.C, np.diag(box.probe(q)[0]), scale), tuple(int(x) for x in order[:box.N//2]), q


def head(args, scale, q):
    return dict(box="x".join(map(str, args.shape)), C=args.C, g_0=G[0], g_1=G[1], scale=scale, q=" ".join(f"{x:g}" for x in q))


def growth(args):
    out = ResultsFile(GROWTH, ["box", "C", "g_0", "g_1", "scale", "q", "f", "t"])
    for scale in args.scale:
        X, half, q = build(args, scale)
        cut, components = X.blocks(sites=half), X.blocks(components=args.C//2)
        size = {m: sum(k*min(B) for k, B in ((k, B.shape) for k, B in m(np.zeros((X.S.D,)*args.C, np.int8)))) for m in (cut,)}[cut]
        for t in args.times:
            if all(out.has(head(args, scale, q) | dict(f=f, t=t)) for f in args.f):
                continue
            E = X.elements(t, np.complex64 if args.single else complex)
            for f in args.f:
                row = head(args, scale, q) | dict(f=f, t=t)
                if out.has(row):
                    continue
                start = time.time()
                c = traceless(X.coefficients(E, f))
                if len(args.f) == 1:
                    E = None                                                # the memory is required for 8 sites
                w = np.abs(c)**2
                w /= w.sum(dtype=float)
                rank = np.array([w[i].sum(dtype=float) for i in (X.rank == r for r in range(X.rank.max() + 1))])
                s = schmidt(cut, c)
                row |= {f"rank_{r}": f"{rank[r]:.5f}" if r < len(rank) else 0 for r in range(1, 5)} | {"rank_5+": f"{rank[5:].sum():.5f}", "mean_rank": f"{rank @ np.arange(len(rank)):.4f}"}
                w = w.ravel()
                w.sort()
                w = w.astype(float)
                row |= dict(strings_2=needed(w, 1e-2), strings_4=needed(w, 1e-4), strings_total=w.size, bond_2=needed(s, 1e-2), bond_4=needed(s, 1e-4), entropy=f"{entropy(s):.4f}", bond_max=size, component_2="", component_S="")
                if not args.no_components:
                    s = schmidt(components, c)
                    row |= dict(component_2=needed(s, 1e-2), component_S=f"{entropy(s):.4f}")
                row["seconds"] = round(time.time() - start, 1)
                out.append(row)
                print(*(f"{k}={v}" for k, v in row.items() if k not in ("g_0", "g_1", "q", "seconds")), flush=True)


def truncate(args):
    out = ResultsFile(TRUNCATION, ["box", "C", "g_0", "g_1", "scale", "q", "A", "f", "kind", "size", "eps"])
    sizes = [int(round(x)) for x in 10**np.arange(1, 8.01, 0.5)]
    for scale in args.scale:
        X, half, q = build(args, scale)
        f = args.A/(args.C*X.N) if args.f is None else args.f[0]
        base = head(args, scale, q) | dict(A=args.A, f=round(f, 4))
        if out.has(base | dict(kind="rank", size=1, eps=20)):
            continue
        v, (e, w), _ = X.functional(args.A, f)
        cut, times, found, exact = X.blocks(sites=half), np.arange(0, args.t_max + 1e-9, args.dt), {}, []
        for t in times:
            c = traceless(X.coefficients(X.elements(t), f))
            total = np.sum(c*v)
            exact.append(total)
            order = np.argsort(-np.abs(c.ravel())**2, kind="stable")
            running = np.cumsum(c.ravel()[order]*v.ravel()[order])
            for k in sizes:
                if k <= len(running):
                    found.setdefault(("strings", k), []).append(running[k - 1])
            for r in range(1, X.C*X.N//2 + 1):
                found.setdefault(("rank", r), []).append(np.sum((c*v)[X.rank <= r]))
            s, parts = schmidt(cut, c, v)
            running = np.cumsum(parts)
            for k in sizes:
                if k <= len(running):
                    found.setdefault(("bond", k), []).append(running[k - 1])
            print(f"t={t:.2f} {total:.4f}", flush=True)
        check = np.abs(np.array(exact) - np.exp(-1j*np.outer(times, e)) @ w).max()/w.sum()
        assert check < 1e-8, check
        for (kind, k), x in found.items():
            d = np.array(x) - np.array(exact)
            for eps in (5, 10, 20):
                S = averaged_response(e, w, W, eps)
                y = np.exp(1j*np.outer(W + 1j*eps, times))*d
                error = np.abs(((y[:, 1:] + y[:, :-1]).sum(axis=1)/2*args.dt).real/np.pi).max()/S.max()
                row = base | dict(kind=kind, size=k, eps=eps, error=f"{error:.5f}", largest=f"{np.abs(d).max()/w.sum():.5f}", total={"strings": X.S.D**X.C, "bond": len(parts), "rank": X.C*X.N//2}[kind], t_max=args.t_max, dt=args.dt)
                if not out.has(row):
                    out.append(row)
                if eps == 10:
                    print(*(f"{a}={row[a]}" for a in ("box", "scale", "A", "f", "kind", "size", "error", "largest")), flush=True)


def summary(args):
    with open(TRUNCATION, newline="") as fh:
        table = {}
        for r in csv.DictReader(fh):
            if r["eps"] == "10":
                table.setdefault((r["box"], r["C"], r["scale"], r["A"], r["f"], r["kind"]), []).append((int(r["size"]), 100*float(r["error"])))
    print("box C scale A f kind: size (error in percent at 10 MeV)")
    for k, x in table.items():
        print(*k, ":", ", ".join(f"{a} ({b:.1f})" for a, b in x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("growth", "truncate"):
        p = sub.add_parser(name)
        p.add_argument("shape", type=int, nargs=3)
        p.add_argument("C", type=int)
        if name == "truncate":
            p.add_argument("A", type=int)
            p.add_argument("--t-max", type=float, default=0.6)
            p.add_argument("--dt", type=float, default=0.02)
        else:
            p.add_argument("--times", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0])
            p.add_argument("--no-components", action="store_true")
            p.add_argument("--single", action="store_true", help="single precision")
        p.add_argument("--scale", type=float, nargs="+", default=[1.0])
        p.add_argument("--f", type=float, nargs="+", default=[0.25, 0.5] if name == "growth" else None)
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(growth=growth, truncate=truncate, summary=summary)[args.part](args)
