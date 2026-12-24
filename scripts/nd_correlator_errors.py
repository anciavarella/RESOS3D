"""Increase of errors of the correlators in the LSZ reduction for neutron-deuteron scattering at a large eps (quartet channel).

    python scripts/nd_correlator_errors.py compute A_FM L_MAX WALL [--momenta N] [--steps N]
    python scripts/nd_correlator_errors.py analyze A_FM L_MAX WALL [--momenta N] [--draws N]

The part compute saves the Lanczos coefficients of the full and of the disconnected correlator of Stage 12 (C(L, r_n), omega = 1 MeV) in
data/explore_nd_lanczos_<a>_<l_max>_<wall>_<momenta>.npz, from which the correlators are known at all times and energies. An existing file is not changed.
The part analyze adds errors to the full correlator, computes the amplitude with the LSZ reduction, interpolates it to the momentum of the energy (on_shell_exchange), and fits the scattering length
with the forms power and singular of fit_nd_complex_energy.py. The disconnected correlator is that of two nucleons and has no errors. The rows are appended to data/explore_nd_correlator_errors.csv, and
items that are in the file are skipped. The STM equation is the reference.

source       lattice, or stm for the exact amplitudes at the same fixed momenta, which contains only the error of the interpolation and of the fit
used         number of momenta in the interpolation, up to 0.36 fm^-1 or up to the last one with an overlap Z above 0.5
error, size  none, or a relative error size (x + i y) of the Fourier transform of the full correlator with normal random numbers x and y. common: the same numbers for all elements and energies.
             elements: different numbers for each pair of sources, the same at all energies. independent: different numbers for each pair of sources and each energy.
             connected: as independent, for the connected correlator (full minus disconnected) in place of the full correlator.
             pairs3, pairs4: the error in time of the product of three or four pairs of rank 4 (fit_complex_energy.py), multiplied by the correlator at t = 0. The size is its largest relative value.
time         inf, or 4/eps for the evolution time T = 4/eps
ratio        median of |G/(D - D_disc)| for equal momenta, by which a relative error of the full correlator G is increased in the connected correlator, and ratio_off for different momenta
amp          median of |Z T/(Z T)_exact - 1| at the fixed momenta without errors (the error of the lattice)
damp         root mean square of the relative change of T at the fixed momenta from the added error
df           the same for the amplitude f at the momentum of the energy
f_err        largest |f/f_exact - 1| without errors
a_nd         -1/(k cot delta) at the threshold in fm from the median of the draws, and a_lo and a_hi for the interval with 68 percent of the draws
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from fit_complex_energy import block_error  # noqa: E402
from fit_nd_complex_energy import functions  # noqa: E402
from rlm3d.basis import Params  # noqa: E402
from rlm3d.estimator import fit_real_coefficients  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import NeutronDeuteron  # noqa: E402
from rlm3d.pair_coupling import pair_couplings  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402

OMEGA = 1.0


def compute(args, path):
    p = Params(a=args.a, n_r=round(args.wall/args.a), l_max=args.l_max, omega=OMEGA, c_s=0, c_t=0, n_nucleons=3)
    exact = ThreeBody("quartet")
    N = NeutronDeuteron(p, np.arange(1, args.momenta + 1)*np.pi/(1.5*(p.n_r + 1)*p.a))
    N.set_coupling(pair_couplings(p, E_DEUTERON)).run(args.steps)
    e_0, slope = N.threshold(exact, E_DEUTERON)
    Z = N.overlap(N.extended_pairs(N.poles(exact, E_DEUTERON).real + E_DEUTERON + 1.5*OMEGA))/exact.overlap()
    out = dict(k=N.k, Z=Z, e0=e_0, slope=slope, contact=N.contact, norm=N.norm)
    for name, x in (("full", N.full), ("disc", N.disc)):
        out |= {f"{name}_{q}": np.array([c[i] for c in x]) for i, q in enumerate(("norm", "alpha", "beta", "overlap"))}
    with open(path, "xb") as fh:
        np.savez(fh, **out)
    print(path.name, "Z", Z.round(3), "e_0", round(float(e_0), 3), "slope", round(float(slope), 3))


class Correlators:
    """The full and the disconnected correlators from the saved Lanczos coefficients, with the index (sink, source)."""

    def __init__(self, path, steps=None):
        d = dict(np.load(path))
        self.k, self.Z, self.e0, self.contact, self.norm = (d[q] for q in ("k", "Z", "e0", "contact", "norm"))
        self.spectra = {}
        for name, factor in (("full", 3), ("disc", 1)):
            self.spectra[name] = []
            for norm, alpha, beta, overlap in zip(*(d[f"{name}_{q}"] for q in ("norm", "alpha", "beta", "overlap"))):
                n = steps or len(alpha)
                e, u = eigh_tridiagonal(alpha[:n], beta[:n - 1])
                self.spectra[name].append((e, factor*norm*u[0]*(overlap[:n].T @ u)))

    def initial(self):
        return np.array([w.sum(axis=1) for _, w in self.spectra["full"]]).T

    def transform(self, name, E, t_max=np.inf):
        """-i int_0^t_max dt exp(i z t) C(t) with z = E + e_0 + 3 omega/2."""
        out = []
        for e, w in self.spectra[name]:
            d = E + self.e0 + 1.5*OMEGA - e
            out.append(w @ ((1 if np.isinf(t_max) else 1 - np.exp(1j*d*t_max))/d))
        return np.array(out).T

    def reduction(self, E, t_max=np.inf):
        """The full correlator G, the connected part D - D_disc, and the matrix P of T = P (D - D_disc) P^T."""
        G, H = self.transform("full", E, t_max), self.transform("disc", E, t_max)
        return G, G - H, np.linalg.solve((self.contact + H).T, self.norm.T).T


def interpolation(k, E, exact, nodes=(0.0, 0.3)):
    """The weights w and the constant c of on_shell_exchange, for which f = scale w T w + c."""
    kz = exact.momentum(E)
    q = np.array([kz, *np.maximum(nodes, 1e-3)])
    w = exact.exchange_amplitude(kz, q, E)[0] @ np.linalg.pinv(exact.exchange_amplitude(k, q, E))
    rest = exact.exchange_amplitude(kz, kz, E)[0, 0] - w @ exact.exchange_amplitude(k, k, E) @ w
    return w, exact.scattering_amplitude(rest)


EPS = [((1.0,), "0:2"), ((2.0,), "0:2"), ((4.0,), "0:2"), ((4.0, 6.0, 8.0), "0:2"), ((4.0, 6.0, 8.0), "0:10")]
GRIDS = {"0:10": np.arange(0, 11, 2.0), "0:2": np.arange(0, 2.1, 0.5)}


def analyze(args, path):
    X, C, rng = ThreeBody("quartet"), Correlators(path), np.random.default_rng(1)
    short = Correlators(path, int(0.8*len(np.load(path)["full_alpha"][0])))
    head = dict(a=args.a, l_max=args.l_max, wall=args.wall, momenta=args.momenta)
    out = ResultsFile(ROOT/"data/explore_nd_correlator_errors.csv", [*head, "source", "used", "eps", "energies", "time", "error", "size", "form", "order"])
    n, root = len(C.k), np.sqrt(np.outer(C.Z, C.Z))
    usable = int(np.argmax(C.Z < 0.5)) if C.Z.min() < 0.5 else n           # as in nd_results.py, the pole of the pair and the nucleon was not found above
    counts = sorted({int(np.sum(C.k < 0.36)), usable})
    noise = [(kind, size) for kind in ("common", "elements", "independent", "connected") for size in (0.003, 0.01, 0.03)]
    for eps_set, name in EPS:
        z = np.add.outer(GRIDS[name], 1j*np.array(eps_set)).ravel()
        f_exact, k = np.array([X.amplitude(E) for E in z]), X.momentum(z)
        T_exact = np.array([X.amputated(C.k, C.k, E) for E in z])
        scale = X.scattering_amplitude(1.0)
        for time in ("inf", "4/eps"):
            red = [C.reduction(E, np.inf if time == "inf" else 4/E.imag) for E in z]
            G, conn, P = (np.array(x) for x in zip(*red))
            T = np.einsum("eij,ejk,elk->eil", P, conn, P)*root
            T = (T + T.transpose(0, 2, 1))/2
            conv = max(np.abs(np.linalg.norm(p @ c @ p.T*root - t)/np.linalg.norm(t)) for (_, c, p), t in zip([short.reduction(E, np.inf if time == "inf" else 4/E.imag) for E in z], T))
            for m in counts:
                w, const = zip(*(interpolation(C.k[:m], E, X) for E in z))
                w, const = np.array(w), np.array(const)
                left = np.einsum("ei,i,eij->ej", w, np.sqrt(C.Z[:m]), P[:, :m])         # f changes by scale left dG left
                for source in ("stm", "lattice"):
                    if source == "stm" and time != "inf":
                        continue
                    t = T_exact if source == "stm" else T
                    f0 = const + scale*np.einsum("ei,eij,ej->e", w, t[:, :m, :m], w)
                    cases = [("none", 0.0)] + ([] if source == "stm" else noise + ([("pairs3", ""), ("pairs4", "")] if time == "4/eps" else []))
                    for kind, size in cases:
                        if kind == "none":
                            dG = np.zeros((1,) + G.shape)
                        elif kind.startswith("pairs"):
                            shape, x = block_error(int(kind[-1])), []
                            for E in z:
                                s = np.linspace(0, 4/E.imag, 4001)
                                y = np.exp(1j*E*s)*shape(s)
                                x.append(-1j*np.sum((y[1:] + y[:-1])/2)*s[1])
                            dG = (np.array(x)[:, None, None]*C.initial())[None]
                            size = round(float(np.median(np.abs(dG[0]/G))), 4)
                        else:
                            dims = dict(common=(1, 1, 1), elements=(1, n, n)).get(kind, (len(z), n, n))
                            r = rng.normal(size=(args.draws,) + dims) + 1j*rng.normal(size=(args.draws,) + dims)
                            r = np.tril(r) + np.tril(r, -1).swapaxes(-1, -2) if dims[-1] > 1 else r
                            dG = size*r*(conn if kind == "connected" else G)
                        dT = np.einsum("eij,dejk,elk->deil", P, dG, P, optimize=True)*root
                        df = scale*np.einsum("ei,deij,ej->de", left, dG, left, optimize=True)
                        y = 1/(f0 + df) + 1j*k
                        for form, order in (("power", 1), ("power", 2), ("singular", 2), ("singular", 3)):
                            item = dict(head, source=source, used=m, eps="+".join(f"{s:g}" for s in eps_set), energies=name, time=time, error=kind, size=size, form=form, order=order)
                            if out.has(item):
                                continue
                            A, zero = functions(form, order, z, X), functions(form, order, 1e-6, X)[0].real
                            lo, mid, hi = np.percentile(fit_real_coefficients(A, y, np.abs(f_exact)) @ zero, [16, 50, 84])
                            rms = lambda x: float(np.sqrt(np.mean(np.abs(x)**2)))
                            out.append(dict(item, k_max=round(C.k[m - 1], 3), ratio=round(float(np.median(np.abs(np.einsum("eii->ei", G/conn)[:, :m]))), 1), ratio_off=round(float(np.median(np.abs((G/conn)[:, :m, :m][:, ~np.eye(m, dtype=bool)]))), 2),
                                            amp=round(float(np.median(np.abs(t/T_exact - 1)[:, :m, :m])), 4),
                                            damp=round(rms(dT[:, :, :m, :m]/T[:, :m, :m]), 4), df=round(rms(df/f_exact), 4), f_err=round(float(np.abs(f0/f_exact - 1).max()), 4),
                                            a_nd=round(-1/mid, 3), a_lo=round(-1/lo, 3), a_hi=round(-1/hi, 3), converged=f"{conv:.0e}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["compute", "analyze"])
    ap.add_argument("a", type=float)
    ap.add_argument("l_max", type=int)
    ap.add_argument("wall", type=float)
    ap.add_argument("--momenta", type=int, default=6)
    ap.add_argument("--steps", type=int, default=340)
    ap.add_argument("--draws", type=int, default=400)
    args = ap.parse_args()
    path = ROOT/f"data/explore_nd_lanczos_{args.a:g}_{args.l_max}_{args.wall:g}_{args.momenta}.npz"
    if args.part == "compute":
        if not path.exists():
            compute(args, path)
        sys.exit()
    analyze(args, path)
