"""Scattering length of two nucleons from a fit of p cot(delta) at complex energies E + i eps with a large eps.

    python scripts/fit_complex_energy.py [--a A_FM] [--l-max L] [--omega W] [--wall R] [--draws N] [--scale X]

The exact correlator of the first milestone is used, and errors are added to it. p cot(delta) is fitted with real coefficients of p^2 (fit_effective_range in rlm3d/estimator.py).
The couplings are tuned to a_s at -5 MeV with the same estimator, so that the test measures how errors are increased by the fit and is not a prediction of a_s. The rows are appended to
data/explore_complex_energy.csv, and items that are in the file are skipped.

With --scale X the tuned coupling is multiplied by X. The scattering length is then not an input, and the fits at large eps are compared with those at eps = 1 MeV. The target is empty in this case.

eps          the values of epsilon in the fit in MeV. The energies are 0 to 10 MeV (energies = 0:10) or -10 to 10 MeV (-10:10) in steps of 2 MeV.
order        largest power of p^2
time         inf, or 4/eps for the evolution time T = 4/eps
error        none: the exact correlator.
             common: G(E) is multiplied by 1 + size (x + i y), with the same normal random numbers x and y at all energies and eps.
             independent: the same with different random numbers at every energy and eps.
             pairs3, pairs4: the error of the correlator of three or four pairs with rank 4 (data/explore_pair_powers_*_r4.npz, a = 2 fm, N_r = 12) relative to t = 0 and to the phase of the
             threshold, multiplied by C(0). The size is the largest relative error of G in the fit.
inv_a        -1/a_s from the fit in fm^-1, or its median, and inv_a_std half of the interval that contains 68 percent of the draws
a_s          -1/inv_a, and a_lo and a_hi for inv_a -+ inv_a_std (the order changes if the sign of inv_a changes)
g_over_t     largest |G/T| in the fit, by which a relative error of G is multiplied in T
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.estimator import fit_effective_range, p_cot_delta_complex  # noqa: E402
from rlm3d.exact2b import RelativeBasis  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.spectral import Spectrum  # noqa: E402
from rlm3d.tuning import E_DEUTERON, SCATTERING_LENGTH, contact_expectation, coupling_profile  # noqa: E402

EPS = [(1.0,), (2.0,), (4.0,), (8.0,), (4.0, 6.0, 8.0)]
GRIDS = {"0:10": np.arange(0, 11, 2.0), "-10:10": np.arange(-10, 11, 2.0)}


def block_error(n_pairs):
    """Interpolation of the error of the product of n_pairs pairs, relative to t = 0 and to the phase of the threshold."""
    d = np.load(ROOT/f"data/explore_pair_powers_a2_l0_Nr12_dt0.05_T4_N{n_pairs}_r4.npz")
    e = (d["product"] - d["exact"])*np.exp(1j*n_pairs*E_DEUTERON*d["t"])
    return lambda t: np.interp(t, d["t"], e.real) + 1j*np.interp(t, d["t"], e.imag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--a", type=float, default=1.0)
    ap.add_argument("--l-max", type=int, default=16)
    ap.add_argument("--omega", type=float, default=4.0)
    ap.add_argument("--wall", type=float, default=24.0)
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    head = dict(a=args.a, l_max=args.l_max, omega=args.omega, wall=args.wall, scale=args.scale)
    out = ResultsFile(ROOT/"data/explore_complex_energy.csv", [*head, "channel", "eps", "energies", "order", "time", "error", "size"])
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=args.omega, c_s=0, c_t=0)
    R = RelativeBasis(p)
    phi, rng = R.source_profile(), np.random.default_rng(1)
    for ch, a_s in SCATTERING_LENGTH.items():
        c = args.scale*coupling_profile(R, a_s)
        S = Spectrum(R.hamiltonian(c))
        w, first = S.weights(R.vector(weight=c)), contact_expectation(R, c, phi, phi)
        for eps_set in EPS:
            for name, grid in GRIDS.items():
                E, eps = (x.ravel() for x in np.meshgrid(grid, eps_set, indexing="ij"))
                for time in ("inf", "4/eps"):
                    G = np.array([S.transform(w, e, s, 1.5*p.omega, np.inf if time == "inf" else 4/s) for e, s in zip(E, eps)])
                    T = first + G
                    exact = first + np.array([S.transform(w, e, s, 1.5*p.omega) for e, s in zip(E, eps)])
                    weight = np.abs(T**2/G)                 # inverse of the error of 1/T for a constant relative error of G
                    weight /= weight.max()
                    cases = [("none", 0.0)] + [(k, s) for k in ("common", "independent") for s in (0.01, 0.03)]
                    if time == "4/eps":
                        cases += [("pairs3", ""), ("pairs4", "")]
                    for kind, size in cases:
                        if kind == "none":
                            d = np.zeros((1, len(E)))
                        elif kind in ("common", "independent"):
                            n = 1 if kind == "common" else len(E)
                            d = size*(rng.normal(size=(args.draws, n)) + 1j*rng.normal(size=(args.draws, n)))
                        else:
                            f, d = block_error(int(kind[-1])), []
                            for e, s, g in zip(E, eps, G):
                                t = np.linspace(0, 4/s, 4001)
                                y = np.exp(1j*(e + 1j*s)*t)*f(t)
                                d.append(-1j*np.sum(w)*np.sum((y[1:] + y[:-1])/2)*(t[1] - t[0])/g)
                            d = np.array([d])
                            size = round(float(np.abs(d).max()), 4)
                        y = p_cot_delta_complex(1/(T + G*d), E, eps)
                        for order in (0, 1, 2):
                            item = dict(head, channel=ch, eps="+".join(f"{s:g}" for s in eps_set), energies=name, order=order, time=time, error=kind, size=size)
                            if out.has(item):
                                continue
                            k = np.atleast_2d(fit_effective_range(E + 1j*eps, y, order, weight))[:, 0]
                            lo, mid, hi = np.percentile(k, [16, 50, 84])
                            std = (hi - lo)/2
                            out.append(dict(item, target=round(-1/a_s, 5) if args.scale == 1 else "", inv_a=round(mid, 5), inv_a_std=round(std, 5), a_s=round(-1/mid, 3),
                                            a_lo=round(-1/(mid - std), 3), a_hi=round(-1/(mid + std), 3), g_over_t=round(float(np.abs(G/T).max()), 2),
                                            time_error=round(float(np.abs(T/exact - 1).max()), 4)))
        print(ch, "lowest energy", round(S.energies[0] - 1.5*p.omega, 3), flush=True)
