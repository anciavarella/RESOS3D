"""Error of the density response from the evolution of the probe for 4 to 16 nucleons, against the exact response in small open boxes (rlm3d/exact_box.py).

    python scripts/measure_nucleon_number.py run NX NY NZ A [--g G_0 G_1] [--q QX QY QZ] [--states STATE ...] [--forms FORM ...]
    python scripts/measure_nucleon_number.py summary

The box contains at most 8 sites for 16 nucleons and 12 sites for 8 nucleons, and the momentum q is given in fm^-1. The box has walls, so that <Theta_q> does not vanish. The response is that of Theta^dag - <Theta^dag>, and the
elastic part <Theta(t)><Theta^dag> is subtracted from the correlator with the same truncated evolution. Rows are appended to data/explore_nucleon_number.csv, and runs that are in the file are skipped.

form     rank and field of the probe (see measure_response.py). 2:pairs is the rank 2 with the field and the correlations of two nucleons of the nucleus (one_from_three in probe_cubic.py), for the states exact and correlated
state    exact: density and expectation value of the exact ground state, determinant: both from the Hartree-Fock determinant, correlated: both from the determinant multiplied by a function of the distance for each pair, with
         the overlap with the exact state
E_state  energy of this state in MeV
T        time chosen by stopping_time in probe_cubic.py, and estimate is the error that is estimated at this time
error    largest |S(w) - S_exact(w)| for w from 0 to 80 MeV divided by the largest S_exact. S_exact contains all times
error_best   smallest error for all T up to t_max, at the time T_best
t05      largest time for which the error of C(t) is below 0.05 C(0)
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.alpha_cubic import averaged_response  # noqa: E402
from rlm3d.exact_box import ExactNucleus, OpenBox  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.probe_cubic import Expectation, Probe, determinant, determinant_energy, error_estimate, hartree_fock, stopping_time  # noqa: E402

FILE = ROOT/"data/explore_nucleon_number.csv"
W = np.arange(0, 80.1, 1.0)
AVERAGES = (5, 10, 20)


def transform(t, c, eps):
    """S(w) for all last times, as the array (w, time), with the trapezoidal rule."""
    x = np.exp(1j*np.multiply.outer(W + 1j*eps, t))*c*(t[1] - t[0])
    s = np.concatenate([np.zeros((len(W), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    return s.real/np.pi


def connected(value, unit, mean):
    """The Expectation with X - mean in place of X, where unit is that of X = 1."""
    return Expectation(value.one - mean*unit.one, value.two - mean*unit.two)


def determinant_unit(rho):
    G = np.multiply.outer(rho, rho).transpose(0, 2, 1, 3)          # rho[k, k'] rho[l, l'] with the index (k, l, k', l')
    return Expectation(4*rho, 16*G - 4*G.transpose(0, 1, 3, 2))


def run(args):
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "dt", "form", "state", "eps"])
    base = dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1], q=" ".join(f"{x:g}" for x in args.q), dt=args.dt)
    missing = lambda form, state: not (form == "2:pairs" and state == "determinant") and not out.has(base | dict(form=form, state=state, eps=AVERAGES[-1]))
    names = [x for x in args.states if any(missing(f, x) for f in args.forms)]
    if not names:
        return
    start = time.time()
    box = OpenBox(args.shape, args.a, args.g)
    X, n = ExactNucleus(box, args.A//4), args.A//4
    E, psi = X.ground_state()
    theta, right, J = box.probe(args.q)
    rho = X.density(psi)
    mean = 4*np.sum(right*rho)
    chi = X.act(X.one_body(right), psi) - mean*psi
    e, w = X.response(chi)
    e = e - E

    def full(name, state):
        """Density, expectation values, and energy of a state of ExactNucleus."""
        density = X.density(state)
        c, excited = 4*np.sum(right*density), X.act(X.one_body(right), state)
        pairs[name] = X.expectation(state, state).two.real if "2:pairs" in args.forms else None
        return density, [X.expectation(state, excited - c*state), X.expectation(state, X.act(X.one_body(J), state))], float(np.sum(state*X.apply(state)))

    states, pairs, E_HF = {}, {}, float("nan")
    if "exact" in names:
        states["exact"] = full("exact", psi)
    if {"determinant", "correlated"} & set(names):
        # Hartree-Fock from the lowest orbitals of h, from the exact density, and from random densities
        rng, starts = np.random.default_rng(0), [rho]
        for i in range(6):
            u = np.linalg.eigh(box.h + (20*np.diag(rng.normal(size=box.N)) if i else 0))[1][:, :n]
            starts.append(u @ u.T)
        phi, E_HF = min((hartree_fock(box.h, box.V, n, s) for s in starts), key=lambda x: x[1])
    if "determinant" in names:
        r = phi @ phi.T
        m = 4*np.sum(right*r)
        states["determinant"] = r, [connected(determinant(r, right), determinant_unit(r), m), determinant(r, J)], E_HF
    if "correlated" in names:
        # the orbitals of Hartree-Fock and of h are compared
        E_c, psi_c, _, log = min((X.correlated_state(y) for y in (phi, np.linalg.eigh(box.h)[1][:, :n])), key=lambda x: x[0])
        states["correlated"] = full("correlated", psi_c)
        print(f"correlated state {E_c:.2f} MeV, overlap {abs(np.sum(psi*psi_c)):.4f}, ln F", *np.round(log, 3), flush=True)
    steps = round(args.t_max/args.dt)
    t = args.dt*np.arange(steps + 1)
    reference = np.exp(-1j*np.outer(t, e)) @ w
    print(f"{base['box']} A={args.A} E={E:.2f} HF={E_HF:.2f} MeV, density {4*np.diag(rho).min():.2f} to {4*np.diag(rho).max():.2f}, strength {w.sum():.3f}, mean energy {np.sum(e*w)/w.sum():.1f} MeV, {time.time() - start:.0f} s", flush=True)
    for form in args.forms:
        rank, field = int(form[0]), not form.endswith("none")
        for state, (density, values, energy) in states.items():
            if not missing(form, state):
                continue
            P = Probe(box.h, box.V, density if field else None, rank, pairs[state] if form == "2:pairs" else None)
            C = np.array([[x(*y) for x in values] for y in P.evolve(theta, args.dt, steps)])
            estimate, err = error_estimate(t, C[:, 0], C[:, 1]), np.abs(C[:, 0] - reference)/w.sum()
            late = np.flatnonzero(err > 0.05)
            t05 = round(float(t[max(late[0] - 1, 0)]), 4) if len(late) else ""
            for eps in AVERAGES:
                S = averaged_response(e, w, W, eps)
                T, total = stopping_time(t, C[:, 0], estimate, W, eps)
                error = np.abs(transform(t, C[:, 0], eps) - S[:, None]).max(axis=0)/S.max()
                k = round(T/args.dt)
                row = base | dict(form=form, state=state, eps=eps, E=round(E, 3), E_state=round(energy, 3), strength=f"{C[0, 0].real/w.sum():.4f}", T=round(T, 4), estimate=f"{total[k]/S.max():.4f}", error=f"{error[k]:.4f}",
                                  T_best=round(float(t[error.argmin()]), 4), error_best=f"{error.min():.4f}", t05=t05, seconds=round(time.time() - start, 1))
                out.append(row)
                print(*(f"{k}={row[k]}" for k in ("form", "state", "eps", "strength", "T", "estimate", "error", "T_best", "error_best", "t05")), flush=True)


def summary(args):
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            print(*(r[k] for k in ("box", "A", "g_0", "g_1", "form", "state", "eps", "strength", "T", "estimate", "error", "error_best", "t05")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("summary")
    s = sub.add_parser("run")
    s.add_argument("shape", type=int, nargs=3)
    s.add_argument("A", type=int)
    s.add_argument("--a", type=float, default=2.0)
    s.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
    s.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
    s.add_argument("--dt", type=float, default=0.005)
    s.add_argument("--t-max", type=float, default=1.0)
    s.add_argument("--states", nargs="+", default=["exact", "determinant", "correlated"])
    s.add_argument("--forms", nargs="+", default=["1:none", "1:field", "2:none", "2:field", "2:pairs"])
    args = ap.parse_args()
    dict(run=run, summary=summary)[args.part](args)
