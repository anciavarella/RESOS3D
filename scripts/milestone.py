"""First milestone (Stage 6), two nucleons with the leading order contact interaction.

    python scripts/milestone.py phase SET   p cot(delta) and mixing with the exact reference
    python scripts/milestone.py time        dependence on the evolution time T
    python scripts/milestone.py cm          center-of-mass energy from separate correlators
    python scripts/milestone.py omega0      omega = 0 with the analytic center-of-mass factor
    python scripts/milestone.py engine      fast engine against the exact reference

SET is l_max, omega, a, wall, or eps. The parameters other than the one that is changed are those of
the accurate reference in CLAUDE.md. The results are appended to data/stage6_<part>.csv, and rows that
are already in the files are skipped. The couplings are C(r), tuned again for every set of parameters.
No operator is truncated in the exact reference, and the engine is used with delta = 0.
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
from rlm3d.estimator import (cm_factor, fourier, p_cot_delta, p_cot_delta_complex,  # noqa: E402
                             unitarity_ratio)
from rlm3d.exact2b import RelativeBasis  # noqa: E402
from rlm3d.io import ResultsFile, data_name, save_new  # noqa: E402
from rlm3d.prop_numba import NucleonBasis, propagate  # noqa: E402
from rlm3d.sources import CHANNELS, cm_width, pair_source  # noqa: E402
from rlm3d.spectral import Spectrum, one_nucleon  # noqa: E402
from rlm3d.tuning import (SCATTERING_LENGTH, amplitude_from_correlator, channel_amplitude,  # noqa: E402
                          contact_expectation, coupling_profile, wigner_couplings)

BASE = dict(a=1.0, wall=24.0, l_max=16, omega=4.0, eps=2.0)
SETS = dict(l_max=[2, 4, 8, 12, 16, 20, 24], omega=[2.0, 4.0, 8.0, 16.0], a=[0.75, 1.0, 1.5, 2.0],
            wall=[18.0, 24.0, 30.0], eps=[1.0, 2.0, 4.0])
ENERGIES = np.array([0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12.5, 15, 20])


def params(item):
    return Params(a=item["a"], n_r=round(item["wall"]/item["a"]), l_max=item["l_max"],
                  omega=item["omega"], c_s=0, c_t=0)


def result(T, E, eps, a_s):
    """Columns with the results for the amplitude T."""
    x = p_cot_delta_complex(1/T, E, eps)
    return dict(target=round(-1/a_s, 5), pcot=round(float(p_cot_delta(1/T)), 5),
                pcot_eps_re=round(float(x.real), 5), pcot_eps_im=round(float(x.imag), 5),
                unitarity=round(float(unitarity_ratio(1/T, E)), 5))


def phase(name):
    out = ResultsFile(ROOT/"data/stage6_phase.csv", list(BASE))
    for value in SETS[name]:
        item = dict(BASE, **{name: value})
        if out.has(item):
            continue
        p, start, rows = params(item), time.time(), []
        R = RelativeBasis(p)
        phi, phi1 = R.source_profile(), R.source_profile("1s")
        g0 = [R.free_resolvent(E + 1.5*p.omega + 1j*item["eps"]) for E in ENERGIES]
        for ch, a_s in SCATTERING_LENGTH.items():
            c = coupling_profile(R, a_s)
            for E, g in zip(ENERGIES, g0):
                G = R.dress(g, c)
                T = channel_amplitude(R, G, c, phi, phi)
                T10, T11 = (channel_amplitude(R, G, c, phi1, x) for x in (phi, phi1))
                rows.append(dict(item, channel=ch, E=E, **result(T, E, item["eps"], a_s),
                                 mixing=round(abs(T10/T), 5), T00_re=T.real, T00_im=T.imag,
                                 T10_re=T10.real, T10_im=T10.imag, T11_re=T11.real, T11_im=T11.imag))
        for row in rows:
            out.append(row)
        print("phase", item, f"{time.time() - start:.1f} s", flush=True)


def finite_time():
    out = ResultsFile(ROOT/"data/stage6_time.csv", ["channel", "eps", "T"])
    p = params(BASE)
    R = RelativeBasis(p)
    phi = R.source_profile()
    for ch, a_s in SCATTERING_LENGTH.items():
        c = coupling_profile(R, a_s)
        S = Spectrum(R.hamiltonian(c))
        w = S.weights(R.vector(weight=c))
        for eps in (1.0, 2.0, 4.0):
            for t_max in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, np.inf):
                if out.has(dict(channel=ch, eps=eps, T=t_max)):
                    continue
                for E in ENERGIES:
                    G = S.transform(w, E, eps, 1.5*p.omega, t_max)
                    T = amplitude_from_correlator(R, G, c, phi, phi)
                    out.append(dict(channel=ch, eps=eps, T=t_max, E=E, **result(T, E, eps, a_s)))
        print("time", ch, "lowest energy", S.energies[0] - 1.5*p.omega, flush=True)


def center_of_mass():
    """Energies of the center of mass, and p cot(delta) with each of them used as the shift.

    one_nucleon is the frequency of the correlator of one nucleon at late times. bound_state is 3/4 of the
    splitting between the bound state with the center of mass in 0s and in 1s (3S1). The trial state for
    1s is the bound state multiplied by 1s/0s. It lies among the levels of the continuum, so its energy
    is the average over the levels up to 4 omega above the bound state with the squared overlaps as
    weights, and the overlap column is the sum of the weights. The coupling is tuned with the same shift.
    """
    out = ResultsFile(ROOT/"data/stage6_cm.csv", ["a", "wall", "l_max", "omega", "method"])
    for item in (BASE, dict(BASE, omega=8.0), dict(BASE, omega=2.0), dict(BASE, a=2.0),
                 dict(BASE, a=0.75, wall=18.0), dict(BASE, l_max=8)):
        p = params(item)
        R = RelativeBasis(p)
        h, v = one_nucleon(p)
        S1 = Spectrum(h)
        w1 = S1.weights(v)
        S = Spectrum(R.hamiltonian(coupling_profile(R, SCATTERING_LENGTH["3S1"])))
        # multiplication of the bound state by 1s/0s, with R^2 = (r_1^2 + r_2^2 + 2 r_1.r_2)/4
        l = np.arange(p.l_max)
        z = (l + 1)/np.sqrt(4.0*(l + 1)**2 - 1)
        n1, n2 = np.triu_indices(p.n_r)
        y = S.vectors[:, 0].reshape(len(n1), p.l_max + 1)
        r1, r2 = R.r[n1][:, None], R.r[n2][:, None]
        zy = np.zeros_like(y)
        zy[:, 1:] += z*y[:, :-1]
        zy[:, :-1] += z*y[:, 1:]
        trial = (1.5*y - ((r1**2 + r2**2)*y + 2*r1*r2*zy)/(4*cm_width(p)**2)).ravel()
        trial /= np.linalg.norm(trial)
        o = S.weights(trial)
        near = S.energies < S.energies[0] + 4*p.omega
        e1 = np.sum((o*S.energies)[near])/o[near].sum()
        shifts = dict(analytic=(1.5*p.omega, 1.0), one_nucleon=(S1.energies[np.argmax(w1)], w1.max()),
                      bound_state=(0.75*(e1 - S.energies[0]), o[near].sum()))
        phi = R.source_profile()
        for method, (e_cm, overlap) in shifts.items():
            if out.has(dict(a=p.a, wall=item["wall"], l_max=p.l_max, omega=p.omega, method=method)):
                continue
            row = dict(a=p.a, wall=item["wall"], l_max=p.l_max, omega=p.omega, method=method, e_cm=round(e_cm, 5),
                       exact=1.5*p.omega, overlap=round(float(overlap), 4),
                       bound_state_energy=round(S.energies[0] - 1.5*p.omega, 4))
            for ch, a_s in SCATTERING_LENGTH.items():
                c = coupling_profile(R, a_s, e_cm=e_cm)
                for E in (5.0, 10.0):
                    g = R.dress(R.free_resolvent(E + e_cm + 1j*item["eps"]), c)
                    T = channel_amplitude(R, g, c, phi, phi)
                    row[f"pcot_{ch}_{E:g}"] = result(T, E, item["eps"], a_s)["pcot_eps_re"]
            out.append(row)
            print(row, flush=True)


def omega_zero():
    """The penalty is removed, and the correlator is divided by the free center-of-mass factor."""
    out = ResultsFile(ROOT/"data/stage6_omega0.csv", ["a", "l_max", "wall", "omega", "eps", "T"])
    for item, t_max, eps in ((BASE, 1.0, 4.0), (BASE, 2.0, 2.0), (BASE, 1.0, 2.0),
                             (dict(BASE, l_max=8), 1.0, 4.0), (dict(BASE, omega=2.0), 1.0, 4.0),
                             (dict(BASE, a=2.0, wall=10.0, l_max=2), 1.0, 4.0)):
        key = dict(a=item["a"], l_max=item["l_max"], wall=item["wall"], omega=item["omega"], eps=eps,
                   T=t_max)
        if out.has(key):
            continue
        p = params(item)
        trap, free = RelativeBasis(p), RelativeBasis(replace(p, omega=0.0))
        b, phi, rows = cm_width(p), trap.source_profile(), []
        for ch, a_s in SCATTERING_LENGTH.items():
            c = coupling_profile(trap, a_s)
            v = trap.vector(weight=c)
            S0, S1 = Spectrum(free.hamiltonian(c)), Spectrum(trap.hamiltonian(c))
            G0 = S0.transform_divided(S0.weights(v), ENERGIES, eps, t_max, lambda t: cm_factor(t, b))
            for E, G in zip(ENERGIES, G0):
                T0 = amplitude_from_correlator(trap, G, c, phi, phi)
                G1 = S1.transform(S1.weights(v), E, eps, 1.5*p.omega, t_max)
                T1 = amplitude_from_correlator(trap, G1, c, phi, phi)
                r0, r1 = result(T0, E, eps, a_s), result(T1, E, eps, a_s)
                rows.append(dict(key, channel=ch, E=E, target=r0["target"],
                                 pcot_free_re=r0["pcot_eps_re"], pcot_free_im=r0["pcot_eps_im"],
                                 pcot_trap_re=r1["pcot_eps_re"], pcot_trap_im=r1["pcot_eps_im"]))
        for row in rows:
            out.append(row)
        print("omega0", key, flush=True)


def engine():
    """Correlators of the fast engine with 0s and 1s sinks, compared with the exact reference."""
    out = ResultsFile(ROOT/"data/stage6_engine.csv", ["a", "n_r", "l_max", "omega", "eps", "T", "dt"])
    for a, n_r, l_max, omega in ((2.0, 5, 1, 4.0), (2.0, 5, 2, 4.0), (1.0, 10, 2, 4.0), (2.0, 5, 3, 4.0)):
        for t_max, dt, eps in ((1.0, 0.005, 4.0), (1.0, 0.0025, 4.0), (2.0, 0.0025, 4.0)):
            key = dict(a=a, n_r=n_r, l_max=l_max, omega=omega, eps=eps, T=t_max, dt=dt)
            if out.has(key):
                continue
            p = wigner_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=omega, c_s=0, c_t=0))
            R, rows = RelativeBasis(p), []
            f0, f1 = R.source_profile(), R.source_profile("1s")
            steps = round(t_max/dt)
            for name, ch in CHANNELS.items():
                c = ch.coupling(p)
                src = [pair_source(p, ch, s, weight=c) for s in ("0s", "1s")]
                N = NucleonBasis(p, next(iter(src[0])))
                v = np.array([N.vector(s) for s in src])
                x, rec = propagate(N.step(dt), v[0], steps, sinks=v)
                path = ROOT/"data"/data_name("correlator", name, p, dt, t_max, "fast")
                if not path.exists():
                    save_new(path, times=np.arange(steps + 1)*dt, correlator=x, sinks=["0s", "1s"],
                             c_s=p.c_s, c_t=p.c_t, delta=0.0, **{f"record_{k}": q for k, q in
                                                              rec.as_dict().items()})
                S = Spectrum(R.hamiltonian(c))
                e = [R.vector(s, weight=c) for s in ("0s", "1s")]
                exact = np.array([S.correlator(S.weights(e[0], q), np.arange(steps + 1)*dt) for q in e]).T
                err = np.abs(x - exact).max(axis=0)/abs(exact[0, 0])
                G = [fourier(np.arange(steps + 1)*dt, x[:, k], ENERGIES, eps, 1.5*omega) for k in (0, 1)]
                for i, E in enumerate(ENERGIES):
                    T = amplitude_from_correlator(R, G[0][i], c, f0, f0)
                    T10 = contact_expectation(R, c, f1, f0) + G[1][i]
                    g = R.dress(R.free_resolvent(E + 1.5*omega + 1j*eps), c)
                    X, X10 = channel_amplitude(R, g, c, f0, f0), channel_amplitude(R, g, c, f1, f0)
                    r, q = result(T, E, eps, SCATTERING_LENGTH[name]), result(X, E, eps, 1.0)
                    rows.append(dict(key, channel=name, E=E, states=N.dim, peak_rows=rec.peak_rows,
                                     weight_delta=rec.weight_delta, trotter_err_00=f"{err[0]:.3e}",
                                     trotter_err_10=f"{err[1]:.3e}", target=r["target"],
                                     pcot_re=r["pcot_eps_re"], pcot_im=r["pcot_eps_im"],
                                     exact_re=q["pcot_eps_re"], exact_im=q["pcot_eps_im"],
                                     err_T=f"{abs(T/X - 1):.3e}", mixing=round(abs(T10/T), 5),
                                     mixing_exact=round(abs(X10/X), 5)))
            for row in rows:
                out.append(row)
            print("engine", key, "max err_T", max(float(r["err_T"]) for r in rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["phase", "time", "cm", "omega0", "engine"])
    ap.add_argument("set", nargs="?", choices=list(SETS))
    args = ap.parse_args()
    if args.part == "phase":
        if args.set is None:
            ap.error("SET is required")
        phase(args.set)
    else:
        dict(time=finite_time, cm=center_of_mass, omega0=omega_zero, engine=engine)[args.part]()
