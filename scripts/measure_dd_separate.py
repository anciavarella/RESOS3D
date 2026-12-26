"""Scattering of two deuterons with S = 2 from separately evolved operators c(t) with weight 3 and 5 (RESOS with LSZ reduction).

    python scripts/measure_dd_separate.py compute A_FM L_MAX WALL [--operators point] [--t-max T] [--dt DT] [--steps N] [--block N]
    python scripts/measure_dd_separate.py analyze A_FM L_MAX WALL [--operators point]

The correlators with the truncation are those of rlm3d/dd_separate.py, and the exact ones are obtained from the Lanczos recursion of rlm3d/dd_estimator.py in the same basis, with the couplings C(L, r_n). The sources contain the wavefunctions of two
deuterons, or two pairs at one point each with --operators point, and Gaussian functions of the distance of the pairs with centers from 0 to --largest in steps of 2.5 fm. The part compute saves the correlators and the Lanczos coefficients in
data/explore_dd_separate_<operators>_<a>_<l_max>_<wall>.npz.

In the part analyze the difference of the truncated and the exact correlator is interpolated in time with a cubic spline and transformed with a trapezoidal rule from 0 to T, and the external factors of the LSZ reduction are exact. One row is appended to data/explore_dd_separate.csv for each
form and eps, at the energy E = 0.5 MeV above the threshold.

The penalty of the center of mass acts between nucleons of different deuterons, and its truncation has an error also in the disconnected correlator. Therefore, the disconnected correlator is computed with the same truncation, and the connected
correlator is the difference of both. The forms with the ending _full contain the full correlator with the truncation minus the exact disconnected correlator.

form       weight3 and weight5 for operators c(t), weight4 for the second pair as one operator, the same with the ending _full, or zero, a check in which the connected correlator is set to zero
error_t    largest error of the connected correlator at the times 0.2, 0.4, 0.8, and 1.6 MeV^-1 within the run, divided by the largest connected correlator at the same time
dT         largest error of the amplitude T(k', k) for real momenta m pi/(2 (wall + a)) below 0.5 fm^-1, divided by the largest amplitude
df1, df2   relative error of the amplitude f at the momentum of the energy, with an interpolation of degree 1 and 2
a1, a2     scattering length in fm of the truncated correlators from the energies 0.25, 0.5, 0.75, and 1 MeV for both degrees, and exact1, exact2 those of the exact correlators
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, M_N, Params  # noqa: E402
from rlm3d.dd_estimator import Correlators, effective_range, interpolate, momentum, project, run, spherical, threshold, waves  # noqa: E402
from rlm3d.dd_separate import SeparateDeuterons  # noqa: E402
from rlm3d.exact4b import TwoDeuterons  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_propagation import exact_correlators  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

FIT, OMEGA = np.array([0.25, 0.5, 0.75, 1.0]), 1.0


def sources(T, centers, width, operators):
    """The sources of run in dd_estimator.py."""
    b2 = HBARC**2/(4*T.p.m_n*T.p.omega)
    pairs, out = T.deuterons() if operators == "deuteron" else None, []
    for c in centers:
        def F(x, y, z, c=c):
            rho = np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0))
            return (np.pi*b2)**-0.75*np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b2) - (rho - c)**2/(2*width**2))
        F_K = T.multipoles(F)
        out.append(T.source(F_K) if pairs is None else T.deuteron_source(F_K, pairs))
    return np.array(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["compute", "analyze"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--operators", choices=["deuteron", "point"], default="deuteron")
    ap.add_argument("--largest", type=float, default=12.5)
    ap.add_argument("--t-max", type=float, default=2.5)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--block", type=int, default=8)
    args = ap.parse_args()
    path = ROOT/f"data/explore_dd_separate_{args.operators}_{args.a:g}_{args.l_max}_{args.wall:g}.npz"
    if args.part == "compute":
        if path.exists():
            sys.exit(f"{path.name} exists")
        p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=OMEGA, c_s=0, c_t=0, n_nucleons=4)
        T, start = TwoDeuterons(p, pair_couplings(p, E_DEUTERON)), time.time()
        centers, times = np.arange(0, args.largest + 1e-9, 2.5), args.dt*np.arange(round(args.t_max/args.dt) + 1)
        out = run(T, centers, 0.75*2.5, args.steps, args.operators)
        print("exact", T.dim, round(time.time() - start), flush=True)
        Q = SeparateDeuterons(T, sources(T, centers, 0.75*2.5, args.operators))
        forms = zip(("weight5", "weight3", "weight4"), Q.correlators(times, args.block), Q.disconnected(times, args.block))
        out |= {name + part: v for name, x, y in forms for part, v in (("", x), ("_disc", y))}
        full, disc = (factor*np.array([exact_correlators(c, times, False) for c in zip(*(out[f"{name}_{q}"] for q in ("norm", "alpha", "beta", "left")))]).transpose(1, 2, 0)
                      for name, factor in (("full", 2), ("disc", 1)))
        np.savez(path, **out, omega=OMEGA, t=times, exact=full, exact_disc=disc, seconds=time.time() - start)
        print("seconds", round(time.time() - start))
        sys.exit()
    d = dict(np.load(path))
    C, t = Correlators(d), d["t"]
    out = ResultsFile(ROOT/"data/explore_dd_separate.csv", ["operators", "a", "l_max", "wall", "form", "eps"])
    e_0, s, Z = threshold(C, C.g, C.largest)
    k = np.arange(1, 9)*np.pi/(2*(args.wall + args.a))
    k = k[k < 0.5]
    u = np.array([project(C.g, spherical(x)) for x in k]).T
    print("start", np.abs(d["weight5"][0] - d["exact"][0]).max()/np.abs(d["exact"][0]).max(), "e_0", round(e_0, 3), "s", round(s, 3), "Z", round(Z, 3), "momenta", k.round(3))
    connected = d["exact"] - d["exact_disc"]
    for form in ("weight3", "weight4", "weight5", "weight3_full", "weight4_full", "weight5_full", "zero"):
        dC = 0*connected if form == "zero" else d[form[:7]] - (d["exact_disc"] if form.endswith("full") else d[f"{form}_disc"]) - connected

        fine = np.linspace(0, t[-1], 1001)
        change = CubicSpline(t, (dC + dC.transpose(0, 2, 1))/2)(fine)

        def amplitudes(E):
            """T of the exact correlators and its change from the truncation."""
            D, D0 = C(E + e_0)
            dG = D0 - D if form == "zero" else -1j*trapezoid(np.exp(1j*(E + e_0 + C.offset)*fine)[:, None, None]*change, fine, axis=0)
            q = np.linalg.solve(D0, u)
            return [-M_N/(2*np.pi*HBARC**2)*Z*q.T @ x @ q for x in (D - D0, dG)]
        for eps in (1.0, 2.0, 3.0, 4.0, 10.0):
            item = dict(operators=args.operators, a=args.a, l_max=args.l_max, wall=args.wall, form=form, eps=eps)
            if out.has(item):
                continue
            z = FIT + 1j*eps
            f = np.array([[[interpolate(k, x, E, n) for n in (1, 2)] for x in (y[0], y[0] + y[1])] for E, y in ((E, amplitudes(E)) for E in z)])     # [energy, exact or truncated, degree]
            T, dT = amplitudes(0.5 + 1j*eps)
            a = [["" if np.any(np.abs(f[:, i, n]) < 1e-10) else round(float(effective_range(z, 1/f[:, i, n] + 1j*momentum(z))[0]), 2) for n in (0, 1)] for i in (0, 1)]
            row = item | dict(error_t="" if form == "zero" else " ".join(f"{np.abs(dC[i]).max()/np.abs(connected[i]).max():.3f}" for i in (int(round(x/t[1])) for x in (0.2, 0.4, 0.8, 1.6) if x <= t[-1])),
                              dT=round(float(np.abs(dT).max()/np.abs(T).max()), 4), df1=round(float(abs(f[1, 1, 0]/f[1, 0, 0] - 1)), 4), df2=round(float(abs(f[1, 1, 1]/f[1, 0, 1] - 1)), 4),
                              a1=a[1][0], a2=a[1][1], exact1=a[0][0], exact2=a[0][1])
            out.append(row)
            print(*row.values(), flush=True)
