"""Scattering length of two deuterons with S = 2 from the RESOS estimator on the cubic lattice with exact correlators (rlm3d/dd_cubic.py).

    python scripts/measure_dd_cubic.py compute A_FM L [--binding B] [--steps N] [--workers W]
    python scripts/measure_dd_cubic.py analyze

compute  saves the Lanczos coefficients of the source with zero momentum in data/explore_dd_cubic_a<a>_L<L>.npz. An existing file is not changed. L = 5 requires seconds, L = 6 about two minutes, and L = 7 about ten minutes and 3 GB.
analyze  appends the results for all files to data/explore_dd_cubic.csv, and items that are in the file are skipped.

With --binding B the coupling of 3S1 is fitted to the energy -B MeV of the deuteron on the infinite lattice in place of a_s = 5.42 fm, and the name of the file ends with _B<B>.

The energies of the fits are z = i epsilon, i.e. the threshold. The scattering length is the value at z = 0 of a fit to 1/a_dd(z).

fit       linear: 1/a + c z. half: 1/a + c z + d (-M z)^(3/2), which is the first power of z that is not analytic. Both have real coefficients
eps       values of epsilon in MeV, separated by +
input     exact: the exact correlator at all times. cut: the connected correlator is zero after T = 6/epsilon or after the given time.
          error: relative errors of the amplitude of the given size, which are complex normal random numbers. common: the same for all epsilon. independent: different for each epsilon. a_lo and a_hi contain 68 percent of the draws
          scaled: the exact amplitude multiplied by the given factor. For inf, 1/T is zero, so that the result contains no information on the interaction. This is a control
          pairs: the correlator of the pair operators with a field from data/explore_pair_cubic_corr_*_momentum0_*.npz up to its last time, where the form is given in the column size
a_dd      scattering length in fm for the kinetic mass of the deuteron on the lattice. a_mass2: the same for the mass 2 m. The errors of the inputs error and pairs change the amplitude of the estimator in the module, in which the term of the exchange at t = 0 is subtracted
a_s       scattering length of the coupling of 3S1 on the infinite lattice
values    1/a_dd(z) in fm^-1 (real and imaginary part) for each epsilon
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC  # noqa: E402
from rlm3d.cubic import lattice_params  # noqa: E402
from rlm3d.dd_cubic import DeuteronPair, PairAmplitude, coupling_for_binding, deuteron_energy, deuteron_mass, inverse_length  # noqa: E402
from rlm3d.estimator import fit_real_coefficients  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402

FITS = [(fit, eps) for eps in ((0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (1.0, 2.0, 4.0), (2.0, 4.0), (2.0, 4.0, 8.0)) for fit in ("linear", "half")]


def compute(args):
    path = ROOT/f"data/explore_dd_cubic_a{args.a:g}_L{args.L}{f'_B{args.binding:g}' if args.binding else ''}.npz"
    if path.exists():
        return
    a_s = coupling_for_binding(args.a, args.binding) if args.binding else 5.42
    p, start = lattice_params(args.a, args.L, a_3s1=a_s), time.time()
    X = DeuteronPair(p, args.workers, np.float32 if args.L > 6 else float)
    norm, alpha, beta = X.lanczos(args.steps)
    save_new(path, a_s=a_s, a=p.a, L=p.L, E_d=X.E_d, norm=norm, alpha=alpha, beta=beta, seconds=time.time() - start)
    print(path.name, f"{time.time() - start:.0f} s", flush=True)


def scattering_length(y, z, fit, mass):
    """a_dd from the rows of y(z)."""
    columns = [np.ones(len(z)), z] + ([(-mass*z/HBARC**2)**1.5] if fit == "half" else [])
    return 1/fit_real_coefficients(np.array(columns).T, y)[:, 0]


def analyze(args):
    out = ResultsFile(ROOT/"data/explore_dd_cubic.csv", ["a", "L", "a_s", "fit", "eps", "input", "size"])
    for path in sorted((ROOT/"data").glob("explore_dd_cubic_a*_L*.npz")):
        d = np.load(path)
        p = lattice_params(float(d["a"]), int(d["L"]), a_3s1=float(d["a_s"]) if "a_s" in d else 5.42)
        a_s = round(float(d["a_s"]) if "a_s" in d else 5.42, 4)
        mass, args_a = deuteron_mass(p), (p, float(d["E_d"]), float(d["norm"]), d["alpha"], d["beta"])
        A, short = PairAmplitude(*args_a), PairAmplitude(*args_a, steps=int(0.8*len(d["alpha"])))
        head = dict(a=p.a, L=p.L, a_s=a_s, box=p.a*p.L)
        rng = np.random.default_rng(1)

        def write(fit, eps, name, size, T, extra=None):
            z = 1j*np.array(eps)
            T = np.atleast_2d(T)
            lengths = scattering_length(inverse_length(T, z, mass), z, fit, mass)
            other = scattering_length(inverse_length(T, z, 2*p.m_n), z, fit, 2*p.m_n)
            lo, mid, hi = np.percentile(lengths, [16, 50, 84])
            item = head | dict(fit=fit, eps="+".join(f"{e:g}" for e in eps), input=name, size=size)
            if out.has(item):
                return
            conv = np.abs(short.T(z)/A.T(z) - 1).max()
            out.append(item | dict(a_dd=round(mid, 3), a_lo=round(lo, 3), a_hi=round(hi, 3), a_mass2=round(float(np.median(other)), 3), mass_ratio=round(mass/(2*p.m_n), 4), E_d=round(float(d["E_d"]), 4),
                                   E_d_inf=round(deuteron_energy(p, L=48), 4), converged=f"{conv:.0e}", values=" ".join(f"{v:.4f}" for v in inverse_length(T[0], z, mass))))

        for fit, eps in FITS:
            z = 1j*np.array(eps)
            T = A.T(z)
            write(fit, eps, "exact", "", T)
            write(fit, eps, "cut", "6/eps", [A.T(q, 6/e)[0] for q, e in zip(z, eps)])
            for t in (1.0, 2.0, 3.0):
                write(fit, eps, "cut", t, A.T(z, t))
            for factor in (0.5, 2.0, np.inf):
                write(fit, eps, "scaled", factor, T*min(factor, 1e12))
            for size in (0.03, 0.1):
                for name, n in (("common", 1), ("independent", len(eps))):
                    r = (rng.normal(size=(2000, n)) + 1j*rng.normal(size=(2000, n)))/np.sqrt(2)
                    write(fit, eps, name, size, T*(1 + size*r))
            for file in sorted((ROOT/"data").glob(f"explore_pair_cubic_corr_a{p.a:g}_L{p.L}_momentum0_*.npz") if a_s == 5.42 else []):
                name = re.search(r"momentum0_(.*)\.npz", file.name)[1]
                q = np.load(file)
                t, w = q["t"], np.full(len(q["t"]), q["t"][1])
                w[[0, -1]] /= 2
                error = (q["corr"] - q["exact"])*np.exp(2j*float(d["E_d"])*t)*float(d["norm"])          # relative to the threshold
                dG = np.array([-1j*np.sum(w*np.exp(1j*x*t)*error) for x in z])
                write(fit, eps, "pairs", name, A.T(z, t[-1]) + A.volume*z**2*dG/2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("analyze")
    s = sub.add_parser("compute")
    s.add_argument("a", type=float)
    s.add_argument("L", type=int)
    s.add_argument("--binding", type=float)
    s.add_argument("--steps", type=int, default=150)
    s.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    dict(compute=compute, analyze=analyze)[args.part](args)
