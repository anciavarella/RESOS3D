"""Error of the Fourier transform of the correlators of scripts/measure_tuned.py, which is the quantity that enters the estimator.

    python scripts/transform_error.py [--epsilon EPS ...] [--energies MIN MAX] [--trap]

For G(E) = int_0^T dt exp(i E t - epsilon t) C(t), the table contains max_E |G_truncated - G_exact|/max_E |G_exact - G_pairs| (error) and the same with a bound of the numerator from the estimate of the
error, int dt exp(-epsilon t) estimate(t) (bound), where G_pairs is that of pairs which evolve separately. For runs without a reference the truncated correlator replaces the exact one in the denominator. T is the length of the run, and the
part after T is omitted in all correlators. The files are data/explore_tuned_free.csv or, with --trap, data/explore_tuned.csv. No file is written.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

DATA = Path(__file__).resolve().parents[1]/"data"


def largest(t, f, epsilon, limits=(-400, 400)):
    """max_E |int dt exp(i E t - epsilon t) f(t)| for energies between the limits in MeV."""
    E = np.linspace(*limits, 1601)
    return np.abs(trapezoid(np.exp(1j*np.outer(E, t) - epsilon*t)*f, t, axis=1)).max()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--epsilon", type=float, nargs="+", default=[4.0, 10.0, 20.0])
    ap.add_argument("--trap", action="store_true")
    ap.add_argument("--energies", type=float, nargs=2, default=[-400.0, 400.0], help="limits of E in MeV")
    args = ap.parse_args()
    name = "explore_tuned" if args.trap else "explore_tuned_free"
    print("l_max modes A weight T source | epsilon: error, bound")
    for r in csv.DictReader(open(DATA/f"{name}.csv")):
        d = np.load(DATA/f"{name}_{r['file']}.npz")
        t, best = d["t"], d["exact"] if "exact" in d else d["product"]
        line = []
        for e in args.epsilon:
            scale = largest(t, best - d["separate"], e, args.energies)
            error = f"{largest(t, d['product'] - best, e, args.energies)/scale:.2f}" if "exact" in d else "-"
            line.append(f"{e:g}: {error}, {trapezoid(np.exp(-e*t)*d['estimate'], t)/scale:.2f}")
        print(r["l_max"], r["n_modes"], r["A"], r["weight"], r["T"], r["source"], "|", " | ".join(line))
