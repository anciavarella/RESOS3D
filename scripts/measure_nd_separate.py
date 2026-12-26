"""Neutron-deuteron amplitude of the quartet channel from separately evolved operators c(t) with weight 3 (RESOS with LSZ reduction).

    python scripts/measure_nd_separate.py compute A_FM L_MAX WALL [--momenta N] [--t-max T] [--dt DT] [--steps N]
    python scripts/measure_nd_separate.py analyze A_FM L_MAX WALL [--momenta N]

The correlators are those of rlm3d/nd_separate.py, with the couplings C(L, r_n) and omega = 1 MeV of Stage 12, and the exact ones are obtained from the Lanczos recursion in the same basis. The weight 5 is exact for three nucleons.
Two sources are used, C|F_k> (point, a pair at one point) and the product of the wavefunction of the deuteron and j_0(k rho) (deuteron, the states of extended_pairs). The part compute saves the correlators and the Lanczos coefficients in
data/explore_nd_separate_<a>_<l_max>_<wall>_<momenta>.npz.

In the part analyze the difference of the truncated and the exact connected correlator is transformed with a trapezoidal rule from 0 to T and multiplied by the external factors of the LSZ reduction, which are exact. Therefore, the error of the
amplitude contains only the truncation. One row is appended to data/explore_nd_separate.csv for each source, form, and eps.

The reduction contains only the momenta below 0.42 fm^-1 with an overlap Z above 0.5. For the source deuteron the interpolation to the momentum of the energy uses the wavefunction of the deuteron (on_shell_weights).

form       weight3, or half for <0| O(t/2) O^dag(-t/2) |0> with weight 3 for both operators, which requires the state of three nucleons. The form zero is a check in which the connected correlator is set to zero.
error_t    largest error of the connected correlator at the times 0.2, 0.4, and 0.8 MeV^-1, divided by the largest connected correlator at the same time
T_lattice  largest relative difference of T(k', k) from the exact correlators and T of the STM equation at the energy E in MeV, which is the error of the lattice
damp       largest error of T(k', k) from the truncation divided by the largest T(k', k), at the energy E
f_interp   relative error of the amplitude f at the momentum of the energy from the interpolation of T of the STM equation
f_lattice  relative difference of f from the exact correlators and f of the STM equation
df         relative error of f from the truncation
a_exact    scattering length in fm of the exact correlators from the fit of Stage 13 at E = 0.25, 0.5, and 0.75 MeV, a_trunc that of the truncated ones, and a_stm that of the STM equation with the same fit
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from rlm3d.basis import Params  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import NeutronDeuteron, effective_range, on_shell_weights, resolvent  # noqa: E402
from rlm3d.nd_propagation import exact_correlators  # noqa: E402
from rlm3d.nd_separate import SeparateQuartet  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

OMEGA, FIT, COEFFICIENTS = 1.0, np.array([0.25, 0.5, 0.75]), ("norm", "alpha", "beta", "overlap")


def compute(p, momenta, times, steps, X):
    """The correlators of both sources and the Lanczos coefficients of the exact correlators."""
    N = NeutronDeuteron(p, momenta).set_coupling(pair_couplings(p, E_DEUTERON)).run(steps)
    e_0, slope = N.threshold(X, E_DEUTERON)
    bound = N.extended_pairs(N.poles(X, E_DEUTERON).real + E_DEUTERON + 1.5*OMEGA)
    Z = N.overlap(bound)/X.overlap()
    bound /= np.linalg.norm(bound, axis=1)[:, None]
    m, out = len(N.k), dict(t=times, k=N.k, Z=Z, e0=e_0, slope=slope, norm=N.norm, contact=N.contact)
    for name, sources, runs in (("point", N.sources, (N.full, N.disc)), ("deuteron", bound, N.run_operator(bound, steps))):
        for part, x in zip(("full", "disc"), runs):
            out |= {f"{name}_{part}_{q}": np.array([c[i] for c in x]) for i, q in enumerate(COEFFICIENTS)}
        Q = SeparateQuartet(N, sources)
        full, disc = Q.truncated(times)
        F, D = (np.array([exact_correlators(c, times, sym) for c in x]).transpose(1, 2, 0)[:, :m] for x, sym in zip(runs, (True, False)))
        out |= {f"{name}_{q}": v for q, v in dict(weight3=full - disc, half=Q.half_time(times) - D, exact=F - D, disc=D).items()}
    return out


def reduction(d, name, E, m):
    """(D - D_disc, P) with sqrt(Z' Z) T = P (D - D_disc) P^T for the exact correlators of a source, for the first m momenta."""
    z, n = E + d["e0"] + 1.5*OMEGA, len(d["k"])
    G, H = (np.array([resolvent(c, z) for c in zip(*(d[f"{name}_{part}_{q}"] for q in COEFFICIENTS))]).T for part in ("full", "disc"))
    mixed = (d["contact"] + H).T if name == "point" else H[n:]
    return (3*G - H[:n])[:m, :m], np.sqrt(d["Z"][:m])[:, None]*np.linalg.solve(mixed[:m, :m], d["norm"][:m, :m]).T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["compute", "analyze"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--momenta", type=int, default=5)
    ap.add_argument("--t-max", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.025)
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()
    path, X = ROOT/f"data/explore_nd_separate_{args.a:g}_{args.l_max}_{args.wall:g}_{args.momenta}.npz", ThreeBody("quartet")
    if args.part == "compute":
        if path.exists():
            sys.exit(f"{path.name} exists")
        start = time.time()
        p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=OMEGA, c_s=0, c_t=0, n_nucleons=3)
        d = compute(p, np.arange(1, args.momenta + 1)*np.pi/(1.5*(p.n_r + 1)*p.a), args.dt*np.arange(round(args.t_max/args.dt) + 1), args.steps, X)
        np.savez(path, **d, seconds=time.time() - start)
        sys.exit()
    d = dict(np.load(path))
    out = ResultsFile(ROOT/"data/explore_nd_separate.csv", ["a", "l_max", "wall", "momenta", "source", "form", "eps", "E"])
    t, m, scale = d["t"], int(np.argmin(np.append((d["k"] < 0.42) & (d["Z"] > 0.5), False))), X.scattering_amplitude(1.0)
    at, k = [int(round(x/t[1])) for x in (0.2, 0.4, 0.8)], d["k"][:m]
    nodes = (0.0, 0.3) if m > 2 else (0.0,)
    for source in ("point", "deuteron"):
        C, extended = d[f"{source}_exact"], source == "deuteron"
        for form in ("weight3", "half", "zero"):
            dC = 0*C if form == "zero" else d[f"{source}_{form}"] - C

            def amplitudes(E):
                """T and f of the exact correlators, and the same with the truncation."""
                conn, P = reduction(d, source, E, m)
                dG = -conn if form == "zero" else -1j*trapezoid(np.exp(1j*(E + d["e0"] + 1.5*OMEGA)*t)[:, None, None]*dC, t, axis=0)[:m, :m]
                w, c = on_shell_weights(k, E, X, extended, nodes)
                T = [P @ x @ P.T for x in (conn, conn + dG)]
                return T, [c + scale*w @ x @ w for x in T], c + scale*w @ continuum(E) @ w

            def continuum(E):
                return X.amputated_deuteron(k, E) if extended else X.amputated(k, k, E)
            for eps in (1.0, 2.0, 4.0, 10.0):
                z = FIT + 1j*eps
                f = np.array([amplitudes(E)[1] for E in z]).T
                a = [round(float(effective_range(z, 1/g + 1j*X.momentum(z), X)[0]), 3) for g in (*f, np.array([X.amplitude(E) for E in z]))]
                for E in (0.5, 2.0, 5.0):
                    item = dict(a=args.a, l_max=args.l_max, wall=args.wall, momenta=args.momenta, source=source, form=form, eps=eps, E=E)
                    if out.has(item):
                        continue
                    (T, T_t), (f_e, f_t), f_i = amplitudes(E + 1j*eps)
                    T_c, f_c = continuum(E + 1j*eps), X.amplitude(E + 1j*eps)
                    row = item | dict(used=m, error_t="" if form == "zero" else " ".join(f"{np.abs(dC[i]).max()/np.abs(C[i]).max():.3f}" for i in at), T_lattice=round(float(np.abs(T/T_c - 1).max()), 3),
                                      damp=round(float(np.abs(T_t - T).max()/np.abs(T).max()), 3), f_interp=round(float(abs(f_i/f_c - 1)), 4), f_lattice=round(float(abs(f_e/f_c - 1)), 3), df=round(float(abs(f_t/f_e - 1)), 3),
                                      a_exact=a[0], a_trunc=a[1], a_stm=a[2])
                    out.append(row)
                    print(*row.values(), flush=True)
