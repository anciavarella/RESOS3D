"""Accuracy of the RESOS estimator for exact correlators that are known only up to a short time.

    python scripts/scan_time_window.py nn A_FM L [--scales S ...]   two nucleons on the cubic lattice with L^3 sites
    python scripts/scan_time_window.py nd [--a A] [--wall W]        quartet neutron-deuteron amplitude from data/explore_nd_lanczos_*.npz
    python scripts/scan_time_window.py summary

The correlator is given for t <= T with or without errors, and epsilon is changed with T. No operator is propagated. Rows are appended to data/explore_time_window_nn.csv and
data/explore_time_window_nd.csv, and items that are in the files are skipped.

method  zero      the correlator is set to zero after T
        linear, entropy   the extensions of rlm3d/extension.py up to 10/epsilon (linear for nn and entropy for nd)
        inf       the exact correlator at all times. This is the error from a finite epsilon, the lattice, and the fit
size    size of errors relative to C(0), which are independent at every point of the grid. The columns contain the median of the draws, and _lo and _hi the interval with 68 percent of them

nn: a_s is the scattering length from the fit of p cot(delta) with one power of the energy at 0 to 10 or 0 to 2 MeV (fit_effective_range), and a_exact is that of the coupling on the infinite lattice. scale multiplies
C_S and C_T, so that the scattering length is changed and is not the one of the tuning. inv_dev is 1/a_s - 1/a_exact in fm^-1. dev is the largest |p cot(delta) - ref| in fm^-1, where ref is the
same estimator with the same epsilon for infinite time.
nd: amp is the root mean square of |T/T_inf - 1| at the fixed momenta, where T_inf is the amplitude with the same epsilon for infinite time, and a_nd is the scattering length as in extend_correlators.py. In the target
connected, the difference of the full and the disconnected correlator is known up to T. In the target full, the full correlator is known up to T and the disconnected one at all times. The errors are those of the full correlator.
"""
import argparse
import csv
import math
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from extend_correlators import Extension  # noqa: E402
from fit_nd_complex_energy import functions  # noqa: E402
from nd_correlator_errors import Correlators, OMEGA, interpolation  # noqa: E402
from rlm3d.basis import HBARC, M_N  # noqa: E402
from rlm3d.cubic import WATSON, inverse_amplitude, lattice_params, pair_spectrum  # noqa: E402
from rlm3d.estimator import fit_effective_range, fit_real_coefficients, p_cot_delta_complex  # noqa: E402
from rlm3d.extension import linear_prediction  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402

NN_FILE, ND_FILE = ROOT/"data/explore_time_window_nn.csv", ROOT/"data/explore_time_window_nd.csv"
TIMES = (0.1, 0.2, 0.35, 0.5, 1.0, 2.0)
PRODUCTS = (2.0, 4.0, 6.0)      # epsilon T
STEP = 0.01


def simpson(n):
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return w*STEP/3


def two_nucleons(args):
    out = ResultsFile(NN_FILE, ["a", "L", "channel", "scale", "energies", "T", "eps_T", "method", "size"])
    for ch, scale, (energies, E) in product(("3S1", "1S0"), args.scales, (("0:10", np.arange(0, 11, 2.0)), ("0:2", np.arange(0, 2.1, 0.5)))):
        p = lattice_params(args.a, args.L)
        p = replace(p, c_s=scale*p.c_s, c_t=scale*p.c_t)
        inv_exact = 4*math.pi*(HBARC**2/M_N/CHANNELS[ch].coupling(p) + WATSON/p.a)
        e, w = pair_spectrum(p, ch)
        for T in TIMES:
            for eps_T in PRODUCTS:
                eps = eps_T/T
                z = E + 1j*eps
                n = round(T/STEP) + 1
                total = round(10/eps/STEP) + 1
                total += (total - n) % 2            # an even number of intervals after T
                known = np.array([np.sum(w*(1 - np.exp(1j*(q - e)*T))/(q - e)) for q in z])
                ref = p_cot_delta_complex(inverse_amplitude(p, ch, np.array([np.sum(w/(q - e)) for q in z])), E, eps)
                t = STEP*np.arange(max(total, n))
                y = np.exp(-1j*np.outer(t[:n], e)) @ w
                early = np.full(n, STEP)
                early[[0, -1]] /= 2
                for method, size in (("inf", 0.0), ("zero", 0.0), ("zero", 1e-3), ("zero", 1e-2), ("linear", 0.0), ("linear", 1e-3), ("linear", 1e-2)):
                    item = dict(a=p.a, L=p.L, channel=ch, scale=scale, energies=energies, T=T, eps_T=eps_T, method=method, size=size)
                    if out.has(item):
                        continue
                    rng, inv, dev = np.random.default_rng(1), [], []
                    for _ in range(args.draws if size else 1):
                        r = size*(rng.normal(size=n) + 1j*rng.normal(size=n))/np.sqrt(2)
                        r[0] = 0
                        if method == "inf":
                            v = ref
                        else:
                            G = known - 1j*np.exp(1j*np.outer(z, t[:n])) @ (early*r)
                            if method != "zero" and total > n:
                                x = linear_prediction(y + r, total)[:, 0, 0]
                                G = G - 1j*np.exp(1j*np.outer(z, t[n - 1:total])) @ (simpson(total - n + 1)*x[n - 1:])
                            v = p_cot_delta_complex(inverse_amplitude(p, ch, G), E, eps)
                        inv.append(-fit_effective_range(z, v, 1)[0])
                        dev.append(np.abs(v - ref).max())
                    lo, mid, hi = np.percentile(inv, [16, 50, 84])
                    out.append(item | dict(eps=round(eps, 4), a_exact=round(1/inv_exact, 3), a_s=round(1/mid, 3), inv_dev=round(mid - inv_exact, 5), inv_lo=round(lo - inv_exact, 5),
                                           inv_hi=round(hi - inv_exact, 5), dev=f"{np.median(dev):.5f}"))


def neutron_deuteron(args):
    path = ROOT/f"data/explore_nd_lanczos_{args.a:g}_12_{args.wall:g}_6.npz"
    C, X3 = Correlators(path), ThreeBody("quartet")
    m = int(np.argmax(C.Z < 0.5)) if C.Z.min() < 0.5 else len(C.k)
    root, shift = np.sqrt(np.outer(C.Z, C.Z)), C.e0 + 1.5*OMEGA
    full = [(e - shift, x) for e, x in C.spectra["full"]]
    out = ResultsFile(ND_FILE, ["a", "wall", "T", "eps", "target", "method", "size"])
    for eps in args.eps:
        z = np.arange(0, 2.1, 0.5) + 1j*eps
        _, conn, P = (np.array(x) for x in zip(*[C.reduction(q) for q in z]))
        w, const = (np.array(x) for x in zip(*(interpolation(C.k[:m], q, X3) for q in z)))
        scale, k = X3.scattering_amplitude(1.0), X3.momentum(z)
        f_exact = np.array([X3.amplitude(q) for q in z])
        A, zero = functions("power", 1, z, X3), functions("power", 1, 1e-6, X3)[0].real

        def observables(c):
            T = np.einsum("eij,ejk,elk->eil", P, c, P)*root
            T = ((T + T.transpose(0, 2, 1))/2)[:, :m, :m]
            f = const + scale*np.einsum("ei,eij,ej->e", w, T, w)
            return T, float(-1/(fit_real_coefficients(A, 1/f + 1j*k, np.abs(f_exact)) @ zero)[0])

        T_ref, a_ref = observables(conn)
        for t_max in (0.35, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
            if t_max > 10/eps:
                continue
            X = Extension(full, eps, t_max, 0.02 if abs(t_max/0.02 - round(t_max/0.02)) < 1e-9 else 0.025, 0.03, -10.0)
            G = np.array([C.transform("full", q, t_max) for q in z])
            H = np.array([C.transform("disc", q, t_max) for q in z])
            H_inf = np.array([C.transform("disc", q) for q in z])
            for target, method in (("connected", "zero"), ("full", "entropy")):
                if method == "entropy" and not 0.5 <= t_max <= 4:
                    continue
                for size in (0.0, 1e-3, 1e-2):
                    item = dict(a=args.a, wall=args.wall, T=t_max, eps=eps, target=target, method=method, size=size)
                    if out.has(item):
                        continue
                    rng, values, amps = np.random.default_rng(1), [], []
                    for _ in range(args.draws if size else 1):
                        r = X.noise(rng, size)
                        c = G + X.early(r, z) - H if method == "zero" else G + X.early(r, z) + X.late(method, r, z) - H_inf
                        T, a = observables(c)
                        values.append(a)
                        amps.append(np.sqrt(np.mean(np.abs(T/T_ref - 1)**2)))
                    lo, mid, hi = np.percentile(values, [16, 50, 84])
                    out.append(item | dict(eps_T=eps*t_max, amp=round(float(np.median(amps)), 4), a_inf=round(a_ref, 3), a_nd=round(mid, 3), a_lo=round(lo, 3), a_hi=round(hi, 3)))


def summary():
    for path in (NN_FILE, ND_FILE):
        if path.exists():
            with open(path, newline="") as fh:
                for row in csv.reader(fh):
                    print(" ".join(row))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("summary")
    s = sub.add_parser("nn")
    s.add_argument("a", type=float)
    s.add_argument("L", type=int)
    s.add_argument("--scales", type=float, nargs="+", default=[0.9, 1.0, 1.1])
    s.add_argument("--draws", type=int, default=20)
    s = sub.add_parser("nd")
    s.add_argument("--a", type=float, default=2.0)
    s.add_argument("--wall", type=float, default=24.0)
    s.add_argument("--eps", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    s.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    dict(summary=lambda a: summary(), nn=two_nucleons, nd=neutron_deuteron)[args.part](args)
