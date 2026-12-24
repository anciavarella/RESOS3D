"""Neutron-deuteron scattering length of the quartet channel from fits of k cot(delta) at complex energies E + i eps.

    python scripts/fit_nd_complex_energy.py [--draws N]

The amplitude is that of the STM equation in the continuum (rlm3d/three_body_continuum.py), without a lattice. k cot(delta) has a singularity from the exchange of a nucleon at -B_d/3 and a
threshold for the breakup at B_d, where B_d is the binding energy of the deuteron. The rows are appended to data/explore_nd_complex_energy.csv, and items that are in the file are skipped.

eps, energies  the values in the fit in MeV. The energies are 0 to 10 MeV in steps of 2 MeV (0:10), or 0 to 2 MeV in steps of 0.5 MeV (0:2).
form           power: powers of the energy (effective range expansion). conformal: powers of the variable w of conformal_variable in rlm3d/estimator.py, which contains the two singularities.
               singular: powers of the energy and two further terms with real coefficients, the logarithm of the exchange of a nucleon and (B_d - z)^2 log(B_d - z) for the breakup.
order          largest power, with real coefficients
error, size    none, or a relative error of the amplitude, size (x + i y) with normal random numbers x and y that are common to all energies or independent. This is the
               error of the connected amplitude. The error of the correlator is increased by the subtraction of the disconnected part and by the LSZ reduction, which are not included.
inv_a          -1/a_nd in fm^-1 (median of the draws), and inv_a_std half of the interval with 68 percent of the draws
a_nd           -1/inv_a in fm, and a_lo and a_hi for inv_a -+ inv_a_std
residual       largest difference of the fit and k cot(delta) in fm^-1 without errors
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.estimator import conformal_variable, fit_real_coefficients  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

EPS = [(0.5,), (1.0,), (2.0,), (4.0,), (8.0,), (4.0, 6.0, 8.0), (1.0, 2.0, 4.0)]
GRIDS = {"0:10": np.arange(0, 11, 2.0), "0:2": np.arange(0, 2.1, 0.5)}

def functions(form, order, z, X):
    """The functions of the fit in the columns, for the energies z relative to the threshold."""
    B, z = -E_DEUTERON, np.atleast_1d(np.asarray(z, complex))
    x = conformal_variable(z, B/3, B) if form == "conformal" else z/B
    A = x[:, None]**np.arange(order + 1)
    if form == "singular":
        k2, g2 = X.momentum(z)**2, X.gamma**2
        A = np.column_stack([A, g2/k2*np.log((9*k2/4 + g2)/(k2/4 + g2)), (1 - z/B)**2*np.log(1 - z/B)])
    return A


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--draws", type=int, default=4000)
    args = ap.parse_args()
    out = ResultsFile(ROOT/"data/explore_nd_complex_energy.csv", ["eps", "energies", "form", "order", "error", "size"])
    X, rng, B = ThreeBody("quartet"), np.random.default_rng(1), -E_DEUTERON
    target = 1/complex(X.amplitude(1e-6)).real
    print("a_nd of the equation", -1/target, "fm")
    for eps_set in EPS:
        for name, grid in GRIDS.items():
            z = np.add.outer(grid, 1j*np.array(eps_set)).ravel()
            f = np.array([X.amplitude(x) for x in z])
            k = X.momentum(z)
            for form in ("power", "conformal", "singular"):
                for kind, size in [("none", 0.0)] + [(n, s) for n in ("common", "independent") for s in (0.01, 0.03)]:
                    n = dict(none=0, common=1, independent=len(z))[kind]
                    d = size*(rng.normal(size=(args.draws, n)) + 1j*rng.normal(size=(args.draws, n))) if n else np.zeros((1, 1))
                    y = 1/(f*(1 + d)) + 1j*k
                    for order in range(5):
                        item = dict(eps="+".join(f"{s:g}" for s in eps_set), energies=name, form=form, order=order, error=kind, size=size)
                        if out.has(item) or order + 3 > 2*len(z) - 2:
                            continue
                        A, zero = functions(form, order, z, X), functions(form, order, 1e-6, X)[0].real
                        c = fit_real_coefficients(A, y, np.abs(f)) @ zero
                        lo, mid, hi = np.percentile(c, [16, 50, 84])
                        std = (hi - lo)/2
                        residual = np.abs(A @ fit_real_coefficients(A, 1/f + 1j*k, np.abs(f))[0] - 1/f - 1j*k).max()
                        out.append(dict(item, target=round(target, 5), inv_a=round(mid, 5), inv_a_std=round(std, 5), a_nd=round(-1/mid, 3), a_lo=round(-1/(mid - std), 3),
                                        a_hi=round(-1/(mid + std), 3), residual=f"{residual:.1e}", w_max=round(float(np.abs(conformal_variable(z, B/3, B)).max()), 3)))
