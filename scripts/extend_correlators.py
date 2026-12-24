"""Extension of exact correlators in time and its effect on the scattering observables (Stage 15).

    python scripts/extend_correlators.py compute           spectra of the two-nucleon correlators (about one minute)
    python scripts/extend_correlators.py nn T_MAX ...      p cot(delta) of two nucleons
    python scripts/extend_correlators.py nd T_MAX ... [--wall W] [--a A]   quartet scattering length
    python scripts/extend_correlators.py summary           tables of both files

The correlators are known at all times from their spectra. Only the values for t <= t_max are given to the methods
of rlm3d/extension.py, with errors added, and the estimators are applied to the result. No operator is propagated.
Two nucleons use the accurate reference (a = 1 fm, l_max = 16, omega = 4 MeV, wall at 24 fm) with epsilon = 2 MeV,
and the neutron and the deuteron use data/explore_nd_lanczos_*.npz with epsilon = 1 MeV. The part compute writes
data/stage15_spectrum_nn.npz, and an existing file is not changed. The results are appended to
data/stage15_extend_nn.csv and data/stage15_extend_nd.csv, and items that are in the files are skipped.

The Fourier transform for t <= t_max is that of the exact correlator without a filter plus that of the errors. The
later part is the integral of the extended correlator up to 10/epsilon. The correlator is filtered before the extension,
so that the methods use only the values up to t_max. The errors are complex normal random numbers that are independent
at every point of the grid. Their size is relative to C(0), or to (C_ii(0) C_jj(0))^(1/2) for several sources.

method  zero      the correlator is zero after t_max
        linear, entropy, positive   the methods of rlm3d/extension.py
        exact     the filtered exact correlator after t_max. This is the error of the filter and of the grid
target  full, or connected if the difference of the full and the disconnected correlator is extended (nd). In the
        case full the disconnected correlator is exact at all times, since it is that of two nucleons
reference for both systems is the same estimator with the exact correlator at all times

nn: dev is the largest |p cot(delta)/reference - 1| for the energies 0 to 10 MeV, and dev_abs the largest difference in
fm^-1. nd: a_nd is the scattering length from the fit with one power of the energy at 0 to 2 MeV, amp the root
mean square of the relative error of the amplitude at the fixed momenta. The columns contain the median of the draws, and _hi
the value below which 84 percent of them are, or _lo and _hi the interval with 68 percent of them.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from fit_nd_complex_energy import functions  # noqa: E402
from nd_correlator_errors import Correlators, OMEGA, interpolation  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.estimator import fit_real_coefficients, p_cot_delta_complex  # noqa: E402
from rlm3d.exact2b import RelativeBasis  # noqa: E402
from rlm3d.extension import WIDTH, linear_prediction, low_pass, maximum_entropy, positive_spectrum  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.spectral import Spectrum  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import SCATTERING_LENGTH, contact_expectation, coupling_profile  # noqa: E402

SPECTRUM = ROOT/"data/stage15_spectrum_nn.npz"
NN_FILE, ND_FILE = ROOT/"data/stage15_extend_nn.csv", ROOT/"data/stage15_extend_nd.csv"
SIZES = (0.0, 1e-4, 1e-3)
METHODS = ("exact", "zero", "linear", "entropy", "positive")


class Extension:
    """The Fourier transform of a correlator after t_max from its values up to t_max.

    spectra is a list with (energies, weights[sink]) for every source, with the energies relative to the threshold.
    """

    def __init__(self, spectra, eps, t_max, step, width, low):
        self.spectra, self.eps, self.step = spectra, eps, step
        self.n = round(t_max/step) + 1                          # points up to t_max
        self.given = round((t_max - WIDTH*width)/step) + 1      # points of the filtered correlator
        self.total = round(10/eps/step) + 1
        self.total += 1 - (self.total - self.n) % 2             # an even number of intervals after t_max
        self.t = step*np.arange(self.total)
        self.y = np.array([(w*low_pass(e, width)) @ np.exp(-1j*np.outer(e, self.t)) for e, w in spectra]).transpose(2, 1, 0)
        self.y0 = np.array([w.sum(axis=1) for _, w in spectra])
        self.scale = np.sqrt(np.outer(np.diag(self.y0), np.diag(self.y0)))
        top = np.pi/step
        self.grid = np.arange(low, top, min(0.25, 0.5/t_max))    # the phase between two energies is at most 0.5

    def noise(self, rng, size):
        """Symmetric matrices of errors at the points up to t_max. The value at t = 0 is known."""
        s = len(self.y0)
        r = (rng.normal(size=(self.n, s, s)) + 1j*rng.normal(size=(self.n, s, s)))/np.sqrt(2)
        r = np.tril(r) + np.tril(r, -1).transpose(0, 2, 1)
        r[0] = 0
        return size*r*self.scale

    def early(self, noise, z):
        w = np.full(self.n, self.step)
        w[[0, -1]] /= 2
        return -1j*np.tensordot(np.exp(1j*np.outer(z, self.t[:self.n]))*w, noise, 1)

    def late(self, method, noise, z):
        """-i int dt exp(i z t) y(t) from t_max to the last time with Simpson's rule."""
        y = self.y[:self.given] + noise[:self.given]
        if method == "zero":
            return 0.0
        if method == "exact":
            x = self.y
        elif method == "linear":
            x = linear_prediction(y, self.total)
        elif method == "entropy":
            x = maximum_entropy(y, self.total)
        else:
            x = positive_spectrum(y, self.t[:self.given], self.t, self.grid)
        t = self.t[self.n - 1:]
        w = np.ones(len(t))
        w[1:-1:2], w[2:-1:2] = 4, 2
        return -1j*np.tensordot(np.exp(1j*np.outer(z, t))*w*self.step/3, x[self.n - 1:], 1)


def compute():
    p = Params(a=1.0, n_r=24, l_max=16, omega=4.0, c_s=0, c_t=0)
    R, out = RelativeBasis(p), {}
    phi = R.source_profile()
    for ch, a_s in SCATTERING_LENGTH.items():
        c = coupling_profile(R, a_s)
        S = Spectrum(R.hamiltonian(c))
        out |= {f"energy_{ch}": S.energies - 1.5*p.omega, f"weight_{ch}": S.weights(R.vector(weight=c)),
                f"first_{ch}": contact_expectation(R, c, phi, phi)}
    save_new(SPECTRUM, **out)


def cases(args):
    for size in SIZES:
        for method in METHODS:
            if method == "exact" and size:
                continue
            yield method, size, args.draws if size else 1


def two_nucleons(args):
    d, eps = np.load(SPECTRUM), 2.0
    E = np.arange(0, 11, 2.0)
    z = E + 1j*eps
    out = ResultsFile(NN_FILE, ["channel", "eps", "t_max", "method", "size"])
    for t_max in args.t_max:
        for ch in SCATTERING_LENGTH:
            e, w, first = (d[f"{q}_{ch}"] for q in ("energy", "weight", "first"))
            X = Extension([(e, w[None])], eps, t_max, 0.01, 0.015, -10.0)
            known = np.array([np.sum(w*(1 - np.exp(1j*(q - e)*t_max))/(q - e)) for q in z])
            ref = p_cot_delta_complex(1/(first + np.array([np.sum(w/(q - e)) for q in z])), E, eps).real
            for method, size, draws in cases(args):
                item = dict(channel=ch, eps=eps, t_max=t_max, method=method, size=size)
                if out.has(item):
                    continue
                rng, x = np.random.default_rng(1), []       # the same errors for all methods
                for _ in range(draws):
                    r = X.noise(rng, size)
                    G = known + (X.early(r, z) + X.late(method, r, z)).ravel() if method != "zero" else known + X.early(r, z).ravel()
                    x.append(p_cot_delta_complex(1/(first + G), E, eps).real)
                x = np.array(x)
                dev, diff = np.abs(x/ref - 1).max(axis=1), np.abs(x - ref).max(axis=1)
                out.append(item | dict(draws=draws, dev=f"{np.median(dev):.4f}", dev_hi=f"{np.percentile(dev, 84):.4f}",
                                       dev_abs=f"{np.median(diff):.4f}", dev_abs_hi=f"{np.percentile(diff, 84):.4f}",
                                       ref_0=round(ref[0], 5), value_0=round(float(np.median(x[:, 0])), 5)))
                print(*out_row(out.path), flush=True)


def out_row(path):
    with open(path, newline="") as fh:
        return list(csv.reader(fh))[-1]


def neutron_deuteron(args):
    path = ROOT/f"data/explore_nd_lanczos_{args.a:g}_12_{args.wall:g}_6.npz"
    C, X3, eps = Correlators(path), ThreeBody("quartet"), 1.0
    z = np.arange(0, 2.1, 0.5) + 1j*eps
    m = int(np.argmax(C.Z < 0.5)) if C.Z.min() < 0.5 else len(C.k)
    root = np.sqrt(np.outer(C.Z, C.Z))
    shift = C.e0 + 1.5*OMEGA
    red = [C.reduction(q) for q in z]
    G, conn, P = (np.array(x) for x in zip(*red))
    H = G - conn
    w, const = (np.array(x) for x in zip(*(interpolation(C.k[:m], q, X3) for q in z)))
    scale = X3.scattering_amplitude(1.0)
    f_exact, k = np.array([X3.amplitude(q) for q in z]), X3.momentum(z)
    A, zero = functions("power", 1, z, X3), functions("power", 1, 1e-6, X3)[0].real

    def observables(c):
        T = np.einsum("eij,ejk,elk->eil", P, c, P)*root
        T = ((T + T.transpose(0, 2, 1))/2)[:, :m, :m]
        f = const + scale*np.einsum("ei,eij,ej->e", w, T, w)
        return T, float(-1/(fit_real_coefficients(A, 1/f + 1j*k, np.abs(f_exact)) @ zero)[0])

    T_ref, a_ref = observables(conn)
    full = [(e - shift, x) for e, x in C.spectra["full"]]
    disc = [(e - shift, x) for e, x in C.spectra["disc"]]
    joined = [(np.concatenate([a[0], b[0]]), np.concatenate([a[1], -b[1]], axis=1)) for a, b in zip(full, disc)]
    out = ResultsFile(ND_FILE, ["a", "wall", "eps", "t_max", "target", "method", "size"])
    for t_max in args.t_max:
        for target, spectra in (("full", full), ("connected", joined)):
            X = Extension(spectra, eps, t_max, 0.02, 0.03, -10.0)
            if target == "connected":           # the errors are those of the full correlator
                y0 = np.array([x.sum(axis=1) for _, x in full])
                X.scale = np.sqrt(np.outer(np.diag(y0), np.diag(y0)))
            known = np.array([C.transform("full", q, t_max) - (C.transform("disc", q, t_max) if target == "connected" else 0) for q in z])
            for method, size, draws in cases(args):
                item = dict(a=args.a, wall=args.wall, eps=eps, t_max=t_max, target=target, method=method, size=size)
                if out.has(item) or (target == "connected" and method in ("entropy", "positive")):
                    continue                    # the connected part has no positive weights
                rng, values, amps = np.random.default_rng(1), [], []
                for _ in range(draws):
                    r = X.noise(rng, size)
                    c = known + X.early(r, z) + X.late(method, r, z) - (H if target == "full" else 0)
                    T, a = observables(c)
                    values.append(a)
                    amps.append(np.sqrt(np.mean(np.abs(T/T_ref - 1)**2)))
                lo, mid, hi = np.percentile(values, [16, 50, 84])
                dev = np.abs(np.array(values) - a_ref)
                out.append(item | dict(draws=draws, momenta=m, a_ref=round(a_ref, 4), a_nd=round(mid, 4), a_lo=round(lo, 4), a_hi=round(hi, 4),
                                       dev=round(float(np.median(dev)), 4), dev_hi=round(float(np.percentile(dev, 84)), 4), amp=round(float(np.median(amps)), 4)))
                print(*out_row(out.path), flush=True)


def summary():
    for path in (NN_FILE, ND_FILE):
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
        for row in [rows[0]] + sorted(rows[1:]):
            print(" | ".join(row))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["compute", "nn", "nd", "summary"])
    ap.add_argument("t_max", type=float, nargs="*")
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--wall", type=float, default=24.0)
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    if args.part == "compute":
        if not SPECTRUM.exists():
            compute()
    elif args.part == "summary":
        summary()
    else:
        (two_nucleons if args.part == "nn" else neutron_deuteron)(args)
