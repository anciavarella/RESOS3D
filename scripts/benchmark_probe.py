"""Time of a step and memory of the evolution of the probe on the periodic cubic lattice (rlm3d/probe_cubic.py).

    python scripts/benchmark_probe.py [--L L ...] [--forms FORM ...] [--pairs] [--repeat N] [--steps N]

The derivative is computed for random theta, Y, and rho and the interaction of the model of helium-4 at a = 2 fm. The step is that of Probe.evolve with dt = 0.01 MeV^-1. Its time does not depend on the values of the coefficients, except for
the first step, in which Y vanishes. Rows are appended to data/explore_speed_probe.csv. Every form is measured in a separate process, and the number of threads is that of NUMBA_NUM_THREADS and OMP_NUM_THREADS.

FORM        engine:picture:scheme:dtype, for example numba:direct:rk4:complex64
--pairs     includes the correlations of two nucleons with a random density of two nucleons
derivative  smallest time of one derivative in seconds, and step is the mean time of the steps after the first one
arrays      largest memory of the evolution in units of one array Y in complex128 and without the input, from the largest memory of the process
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rlm3d.alpha_cubic import potential  # noqa: E402
from rlm3d.cubic import CubicParams  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.probe_cubic import Probe, one_body  # noqa: E402

G = (19.7, -26.4)
FORMS = ("numpy:interaction:rk4:complex128", "numba:interaction:rk4:complex128", "numba:direct:rk4:complex128", "numba:direct:ck45:complex128", "numba:interaction:rk4:complex64", "numba:direct:rk4:complex64",
         "numba:direct:ck45:complex64")


def memory(name):
    """VmRSS, the present memory of the process, or VmHWM, the largest one, in bytes (Linux only)."""
    with open("/proc/self/status") as fh:
        return next(int(x.split()[1])*1024 for x in fh if x.startswith(name))


def inputs(L, pairs):
    p, N, rng = CubicParams(2.0, L, 0.0, 0.0), L**3, np.random.default_rng(0)
    r = rng.normal(size=(N, N))
    rho, D = r @ r.T/N**2, None
    if pairs:
        D = rng.normal(size=(N,)*4)
        D += D.transpose(1, 0, 3, 2).copy()
    return one_body(p), potential(p, G), rho, D


def measure(args, L, form):
    engine, picture, scheme, dtype = form.split(":")
    h, V, rho, D = inputs(L, args.pairs)
    options = dict(pairs=D, engine=engine, picture=picture, scheme=scheme, dtype=np.dtype(dtype))
    N = L**3
    # the compilation at a small size with the same types
    a, b, c, d = inputs(2, args.pairs)
    for _ in Probe(a, b, c, **(options | dict(pairs=d))).evolve(np.eye(8), 0.001, 1):
        pass
    P = Probe(h, V, rho, **options)
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")               # the largest memory is set to the present one
    before, times = memory("VmRSS"), []
    for _ in P.evolve(np.eye(N), 0.01, args.steps):
        times.append(time.perf_counter())
    arrays = (memory("VmHWM") - before)/(16*N**4)
    rng = np.random.default_rng(1)
    Y = np.empty((N,)*4, P.dtype)
    for x in Y:
        x[:] = rng.normal(size=(N,)*3) + 1j*rng.normal(size=(N,)*3)
    theta, out, best = np.ones((N, N), P.dtype), np.empty_like(Y) if engine == "numba" else None, np.inf
    for _ in range(args.repeat):
        start = time.perf_counter()
        P.derivative(theta, Y, out)
        best = min(best, time.perf_counter() - start)
    row = dict(L=L, engine=engine, picture=picture, scheme=scheme, dtype=dtype, pairs=int(args.pairs), threads=os.environ.get("NUMBA_NUM_THREADS", ""), derivative=round(best, 4), step=round((times[-1] - times[1])/(args.steps - 1), 4),
               arrays=round(arrays, 2))
    ResultsFile(ROOT/"data/explore_speed_probe.csv", ["L"]).append(row)
    print(*(f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--L", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--forms", nargs="+", default=FORMS)
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.single:
        measure(args, args.L[0], args.forms[0])
    else:
        for L in args.L:
            for form in args.forms:
                subprocess.run([sys.executable, __file__, "--single", "--L", str(L), "--forms", form, "--repeat", str(args.repeat), "--steps", str(args.steps), *(["--pairs"] if args.pairs else [])], check=True)
