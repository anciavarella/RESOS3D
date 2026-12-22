"""Scans of the numerical parameters with the exact two-nucleon reference (Stage 2 of PLAN.md).

    python scripts/scan_reference.py basis     a, l_max, omega, eps, and the wall position
    python scripts/scan_reference.py time      evolution time T and Trotter step dt, constant coupling
    python scripts/scan_reference.py settled   the same with C(r) and the settled parameters

Each row is appended to data/stage2_scan_<part>.csv when it is finished, and the rows that are
already in the file are skipped. No truncation of an operator occurs in these calculations.

In the basis scan one parameter at a time is changed from two starting points, one with a large l_max
and one at a size intended for the Majorana propagation. Both channels are tuned at E_t = -5 MeV,
with a constant coupling and with the coupling profile C(r) of rlm3d/tuning.py. The infinite
evolution time is taken with the resolvent.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.estimator import (fourier, p_cot_delta, p_cot_delta_complex, unitarity_ratio)  # noqa: E402
from rlm3d.exact2b import PairBasis, RelativeBasis, evolve  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.sources import CHANNELS, cm_width, pair_source  # noqa: E402
from rlm3d.tuning import (E_TUNE, SCATTERING_LENGTH, amplitude_from_correlator,  # noqa: E402
                          channel_amplitude, coupling_profile, tune_constant, wigner_couplings)

ENERGIES = (5.0, 10.0)

LARGE = dict(a=1.0, wall=24.0, l_max=16, omega=4.0, eps=2.0)
SMALL = dict(a=1.0, wall=10.0, l_max=2, omega=4.0, eps=2.0)
VARY = {
    "large": dict(a=[0.75, 1.0, 1.5, 2.0], l_max=[2, 4, 8, 16, 24], omega=[1.0, 2.0, 4.0, 8.0],
                  eps=[1.0, 2.0, 4.0], wall=[12.0, 18.0, 24.0, 30.0]),
    "small": dict(a=[0.5, 1.0, 1.5, 2.0], l_max=[1, 2, 3, 4], omega=[1.0, 2.0, 4.0, 8.0],
                  eps=[1.0, 2.0, 4.0, 8.0], wall=[6.0, 8.0, 10.0, 15.0, 24.0]),
}


def basis_rows(item):
    p = Params(a=item["a"], n_r=round(item["wall"]/item["a"]), l_max=item["l_max"],
               omega=item["omega"], c_s=0, c_t=0)
    R = RelativeBasis(p)
    phi, phi1 = R.source_profile(), R.source_profile("1s")
    eps = item["eps"]
    g0 = [R.free_resolvent(E + 1.5*p.omega + 1j*eps) for E in ENERGIES]
    for ch, a_s in SCATTERING_LENGTH.items():
        const, n_sol = tune_constant(R, a_s, E_TUNE)
        for kind, c in (("constant", const), ("profile", coupling_profile(R, a_s, E_TUNE))):
            for E, g in zip(ENERGIES, g0):
                row = dict(item, n_r=p.n_r, b=round(cm_width(p), 3), channel=ch, coupling=kind,
                           solutions=n_sol if kind == "constant" else 1, target=round(-1/a_s, 4), E=E)
                if c is None:
                    row.update(C_first="", C_last="", pcot="", pcot_eps_re="", pcot_eps_im="",
                               unitarity="", mixing="")
                else:
                    G = R.dress(g, c)
                    T = channel_amplitude(R, G, c, phi, phi)
                    x = p_cot_delta_complex(1/T, E, eps)
                    cc = np.broadcast_to(c, phi.shape)
                    row.update(C_first=round(cc[0], 1), C_last=round(cc[-1], 1),
                               pcot=round(float(p_cot_delta(1/T)), 4),
                               pcot_eps_re=round(x.real, 4), pcot_eps_im=round(x.imag, 4),
                               unitarity=round(float(unitarity_ratio(1/T, E)), 4),
                               mixing=round(abs(channel_amplitude(R, G, c, phi1, phi)/T), 4))
                yield row


def scan_basis():
    keys = ["a", "wall", "l_max", "omega", "eps"]
    out = ResultsFile(ROOT/"data/stage2_scan_basis.csv", keys)
    for name, start in (("large", LARGE), ("small", SMALL)):
        for key, values in VARY[name].items():
            for v in values:
                item = dict(start, **{key: v})
                if out.has(item):
                    continue
                t0 = time.time()
                for row in list(basis_rows(item)):
                    out.append(row)
                print(item, f"{time.time() - t0:.1f} s", flush=True)


def scan_time():
    """Relative errors of G(E) at the small starting point, with a constant coupling."""
    out = ResultsFile(ROOT/"data/stage2_scan_time.csv", ["l_max", "a", "quantity", "eps", "T", "dt"])
    ch = CHANNELS["3S1"]
    for l_max, a in ((1, 1.0), (2, 1.0), (2, 2.0)):
        p = Params(a=a, n_r=round(SMALL["wall"]/a), l_max=l_max, omega=SMALL["omega"], c_s=0, c_t=0)
        R = RelativeBasis(p)
        c, _ = tune_constant(R, SCATTERING_LENGTH["3S1"], E_TUNE)
        p = replace(p, c_s=c)
        v, phi, shift = R.vector(), R.source_profile(), 1.5*p.omega
        n, t_max = 1600, 2.0
        times = np.linspace(0, t_max, n + 1)
        corr = evolve(R.hamiltonian(c), v, v, t_max, n)[:, 0]
        B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
        w = B.vector(pair_source(p, ch))
        trotter = {k: B.trotter_correlator(w, w, t_max/k, k)[:, 0] for k in (100, 200, 400, 800)}
        for eps in (2.0, 4.0, 8.0):
            exact = np.array([phi @ R.dress(R.free_resolvent(E + shift + 1j*eps), c) @ phi
                              for E in ENERGIES])
            for T in (0.25, 0.5, 1.0, 2.0):
                k = round(n*T/t_max)
                G = fourier(times[:k + 1], corr[:k + 1], ENERGIES, eps, shift)
                rows = [("finite T", 0.0, np.abs(G/exact - 1), 0.0)]
                for m, x in trotter.items():
                    j = round(m*T/t_max)
                    if j % 2:
                        continue
                    s = slice(None, None, n//m)
                    # the same quadrature is used for both correlators
                    Gx = fourier(times[s][:j + 1], x[:j + 1], ENERGIES, eps, shift)
                    Ge = fourier(times[s][:j + 1], corr[s][:j + 1], ENERGIES, eps, shift)
                    err = np.abs(x[:j + 1] - corr[s][:j + 1]).max()/abs(corr[0])
                    rows.append(("trotter", t_max/m, np.abs(Gx/Ge - 1), err))
                    rows.append(("quadrature", t_max/m, np.abs(Ge/G - 1), 0.0))
                for quantity, dt, e, err in rows:
                    row = dict(l_max=l_max, a=a, C=round(c, 1), quantity=quantity, eps=eps, T=T, dt=dt,
                               err_G_E5=float(f"{e[0]:.3e}"), err_G_E10=float(f"{e[1]:.3e}"),
                               max_err_corr=float(f"{err:.3e}"))
                    if not out.has(row):
                        out.append(row)
        print("time scan", l_max, a, flush=True)


def scan_settled():
    """T and dt at the settled size a = 2 fm, N_r = 5, omega = 4 MeV, with C_S(r) and C_T(r).

    The sources contain C(r). The errors of the amplitude T(E) include the contact term.
    """
    out = ResultsFile(ROOT/"data/stage2_scan_settled.csv", ["l_max", "channel", "eps", "T", "dt", "E"])
    for l_max in (1, 2):
        p = wigner_couplings(Params(a=2.0, n_r=5, l_max=l_max, omega=4.0, c_s=0, c_t=0))
        R = RelativeBasis(p)
        phi, shift = R.source_profile(), 1.5*p.omega
        for name, ch in CHANNELS.items():
            c = ch.coupling(p)
            v = R.vector(weight=c)
            B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
            w = B.vector(pair_source(p, ch, weight=c))
            g = {(E, eps): R.dress(R.free_resolvent(E + shift + 1j*eps), c)
                 for E in ENERGIES for eps in (2.0, 4.0)}
            for t_max in (0.5, 1.0, 2.0):
                n = round(t_max/0.00125)
                corr = {0.0: (n, evolve(R.hamiltonian(c), v, v, t_max, n)[:, 0])}
                for dt in (0.01, 0.005, 0.0025):
                    k = round(t_max/dt)
                    corr[dt] = (k, B.trotter_correlator(w, w, dt, k)[:, 0])
                for dt, (k, x) in corr.items():
                    for eps in (2.0, 4.0):
                        G = fourier(np.linspace(0, t_max, k + 1), x, ENERGIES, eps, shift)
                        for E, Gx in zip(ENERGIES, G):
                            T = amplitude_from_correlator(R, Gx, c, phi, phi)
                            exact = channel_amplitude(R, g[E, eps], c, phi, phi)
                            y, y0 = (p_cot_delta_complex(1/t, E, eps) for t in (T, exact))
                            row = dict(l_max=l_max, channel=name, eps=eps, T=t_max, dt=dt, E=E,
                                       err_G=float(f"{abs(Gx/((c*phi) @ g[E, eps] @ (c*phi)) - 1):.3e}"),
                                       err_amplitude=float(f"{abs(T/exact - 1):.3e}"),
                                       pcot_re=round(y.real, 4), pcot_im=round(y.imag, 4),
                                       exact_re=round(y0.real, 4), exact_im=round(y0.imag, 4))
                            if not out.has(row):
                                out.append(row)
            print("settled", l_max, name, np.round(c, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["basis", "time", "settled"])
    {"basis": scan_basis, "time": scan_time, "settled": scan_settled}[ap.parse_args().part]()
