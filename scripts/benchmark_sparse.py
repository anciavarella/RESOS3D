"""Time of a step of the separately evolved operators with sparse storage on the cubic lattice (rlm3d/separate_sparse.py).

    python scripts/benchmark_sparse.py [--L L ...] [--A A] [--steps N] [--links FORM ...] [--threads N ...] [--spread] [--label TEXT]
    python scripts/benchmark_sparse.py --rank2 [--L L ...] [--A A] [--steps N] [--delta DELTA] [--dt DT ...] [--dense-max L]

The operators have the weight 5 and the field of the preceding operators, with a = 4 fm, dt = 0.01 MeV^-1, delta = 1e-4, and floor = 0.1. The time of the kernels is measured in a run with one thread, and the last step is recorded. Rows
are appended to data/explore_speed_sparse.csv.

step        time of the last step in seconds, and total is the time of all steps
links, ...  time of the last step in the group of links, the derivative, the sums, and the interaction with its exponential, only for one thread
products    number of products of all operators after the last step
slots       largest number of slots of one hash table in the last step, only for one thread. The block form does not use a table for the links
C           correlator after the last step
label       text that is stored with the row, for example the size of the tables

--rank2     measures the weight 3 with the block form of the links and compares it with the dense arrays of rlm3d/separate_cubic.py for L up to --dense-max, which are integrated with the Runge-Kutta method with the step 0.01 MeV^-1. The rows
            are appended to data/explore_speed_sparse_rank2.csv.
products    largest number of stored products of all operators, and megabytes is their memory. dense_megabytes is the memory of one copy of the dense arrays (calculated)
difference  largest difference of the correlator to the dense arrays for all times, which contains the error of the Trotter step and that of the cutoff
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rlm3d.separate_sparse as sparse  # noqa: E402
from rlm3d.cubic import lattice_params, point_nucleons, product_source  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.separate_cubic import SeparateOperators  # noqa: E402

KERNELS = dict(_links="links", _links_block="links", _derivative="derivative", _sum="sums", _exact_interaction="interaction")
SPREAD = [((0, 0, 0), 0), ((0, 1, 1), 1), ((1, 0, 1), 3), ((1, 1, 0), 2)]


def measured(f, name, seconds, slots):
    def g(*args):
        start = time.perf_counter()
        out = f(*args)
        seconds[name] += time.perf_counter() - start
        if len(out) == 3:
            slots[0] = max(slots[0], len(out[0]))
        return out
    return g


def run(args, L, links, threads, out):
    p = lattice_params(4.0, L)
    modes = next(iter(product_source(p, SPREAD if args.spread else point_nucleons(args.A), False)))
    new = lambda: sparse.SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1, links=links, threads=threads)
    new().step()                    # compilation
    seconds, slots, original = dict.fromkeys(KERNELS.values(), 0.0), [0], {k: getattr(sparse, k) for k in KERNELS}
    X, start = new(), time.perf_counter()
    for k in range(args.steps):
        if k == args.steps - 1:
            last = time.perf_counter()
            if threads == 1:
                for name, f in original.items():
                    setattr(sparse, name, measured(f, KERNELS[name], seconds, slots))
        X.step()
    end = time.perf_counter()
    for name, f in original.items():
        setattr(sparse, name, f)
    row = dict(L=L, A=len(modes), source="spread" if args.spread else "point", steps=args.steps, links=links, threads=threads, label=args.label, step=round(end - last, 4), total=round(end - start, 3))
    row |= {f"{k}_seconds": round(v, 4) if threads == 1 else "" for k, v in seconds.items()}
    row |= dict(products=sum(len(x[0]) for x in X.ops), slots=slots[0] if threads == 1 else "", C=f"{X.vacuum_element(modes):.10f}")
    out.append(row)
    print(*(f"{k}={v}" for k, v in row.items()), flush=True)


def rank2(args):
    out = ResultsFile(ROOT/"data/explore_speed_sparse_rank2.csv", ["L", "A", "dt", "delta", "T"])
    for L in args.L:
        p, T = lattice_params(4.0, L), args.steps*0.01
        modes = next(iter(product_source(p, point_nucleons(args.A), False)))
        items = [dict(L=L, A=args.A, dt=dt, delta=args.delta, T=round(T, 6)) for dt in args.dt]
        items = [x for x in items if not out.has(x)]
        if not items:
            continue
        reference, dense = None, dict(dense_step="", dense_megabytes=round(5*L**9*16*(args.A - 1)/1e6))
        if L <= args.dense_max:
            D, reference = SeparateOperators(p, modes[::-1], 2, "separate"), []
            start = time.perf_counter()
            for _ in range(args.steps):
                D.step(0.01)
                reference.append(D.vacuum_element(modes))
            dense["dense_step"] = round((time.perf_counter() - start)/args.steps, 4)
        for item in items:
            every = round(0.01/item["dt"])
            new = lambda: sparse.SparseOperators(p, modes[::-1], item["dt"], 2, "separate", args.delta, 0.1, links="block")
            new().step()                # compilation
            X, C, products, seconds = new(), [], 0, 0.0
            for _ in range(args.steps):
                start = time.perf_counter()
                for _ in range(every):
                    X.step()
                seconds += time.perf_counter() - start
                products = max(products, sum(len(x[0]) for x in X.ops))
                C.append(X.vacuum_element(modes))
            difference = "" if reference is None else f"{max(abs(x - y) for x, y in zip(C, reference)):.2e}"
            row = item | dict(step=round(seconds/args.steps/every, 4), products=products, megabytes=round(24*products/1e6, 2)) | dense | dict(difference=difference, C=f"{C[-1]:.8f}")
            out.append(row)
            print(*(f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--L", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--A", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--links", nargs="+", choices=sparse.LINKS, default=list(sparse.LINKS))
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--spread", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--rank2", action="store_true")
    ap.add_argument("--delta", type=float, default=1e-5, help="only for --rank2")
    ap.add_argument("--dt", type=float, nargs="+", default=[0.01, 0.005], help="only for --rank2, fractions of 0.01")
    ap.add_argument("--dense-max", type=int, default=4, help="only for --rank2")
    args = ap.parse_args()
    if args.rank2:
        rank2(args)
        sys.exit()
    out = ResultsFile(ROOT/"data/explore_speed_sparse.csv", ["L", "A", "links", "threads"])
    for L in args.L:
        for links in args.links:
            for threads in args.threads:
                run(args, L, links, threads, out)
