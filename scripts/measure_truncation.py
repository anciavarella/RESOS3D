"""Tests of the proposed truncation methods for the evolution of the probe (TRUNCATION_PLAN.md), against the exact response in small open boxes (rlm3d/exact_box.py).

    python scripts/measure_truncation.py run NX NY NZ A [--g G_0 G_1] [--states STATE ...] [--techniques NAME ...] [--cache DIR]
    python scripts/measure_truncation.py diagnose NX NY NZ A [--states STATE ...] [--forms FORM ...] [--cache DIR]
    python scripts/measure_truncation.py baselines
    python scripts/measure_truncation.py summary

The cases, the momentum, the subtraction of the elastic part, and the columns T, estimate, error, T_best, error_best, and t05 are those of measure_nucleon_number.py. Rows are appended to data/explore_truncation.csv, and runs that are
in the file are skipped. The part baselines compares the rows of the techniques 1:field, 2:field, and 2:pairs with data/explore_nucleon_number.csv.

The part diagnose (A0 of the plan) appends to data/explore_truncation_generator.csv the growth rates of the truncated generator, the weight of the modes that increase in the correlator (weight and weight_abs
are the two numbers of growing_modes in probe_truncation.py, and modes_check is the difference of the sum over the modes from the evolution), and the violation of
sum_p c^dag_p y c_p = (A - 2) y by the replacement (consistency in probe_truncation.py) for a random y and for the Y of the evolution at 0.1 MeV^-1. For 8 sites the full matrix of the generator is used, and the
correlator without the modes that increase is appended to data/explore_truncation.csv as the technique FORM+removed.

technique    FORM or FORM+OPTION+..., where FORM is a form of measure_nucleon_number.py (1:field, 2:field, 2:pairs) and the options are those of probe_truncation.technique
For the option stationary, the number of steps, the residuals, and the changes of the densities (stationary_densities in probe_truncation.py) are appended to data/explore_truncation_stationary.csv.

state        exact or correlated (the determinant multiplied by a function of the distance for each pair), for the density, the correlations of two nucleons, and the expectation values
growth       largest growth rate of the truncated generator in MeV (growth_rate in probe_cubic.py), from Arnoldi vectors
coefficients number of complex coefficients that are evolved
step         seconds for one step of the evolution
cache        folder in which the ground states are stored, since that of 16 nucleons requires several minutes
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
from rlm3d.probe_contraction import pair_cumulant  # noqa: E402
from rlm3d.probe_cubic import Probe, error_estimate, growth_rate, hartree_fock, stopping_time  # noqa: E402
from rlm3d.probe_truncation import consistency, growing_modes, technique  # noqa: E402

FILE = ROOT/"data/explore_truncation.csv"
GENERATOR = ROOT/"data/explore_truncation_generator.csv"
STATIONARY = ROOT/"data/explore_truncation_stationary.csv"
OLD = ROOT/"data/explore_nucleon_number.csv"
W = np.arange(0, 80.1, 1.0)
AVERAGES = (5, 10, 20)
KEYS = ["box", "A", "g_0", "g_1", "q", "dt", "technique", "state", "eps"]


def transform(t, c, eps):
    """S(w) for all last times, as the array (w, time), with the trapezoidal rule."""
    x = np.exp(1j*np.multiply.outer(W + 1j*eps, t))*c*(t[1] - t[0])
    s = np.concatenate([np.zeros((len(W), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    return s.real/np.pi


class Case:
    """The exact nucleus in a box, the probe, the exact response, and the states for the density and the expectation values."""

    def __init__(self, shape, A, a, g, q, cache=None):
        self.box, self.A, self.q = OpenBox(shape, a, g), A, q
        self.X, n = ExactNucleus(self.box, A//4), A//4
        name = None if cache is None else Path(cache)/f"ground_{'x'.join(map(str, shape))}_{A}_{a:g}_{g[0]:g}_{g[1]:g}.npz"
        if name is not None and name.exists():
            with np.load(name) as f:
                self.E, self.psi = float(f["E"]), f["psi"]
        else:
            self.E, self.psi = self.X.ground_state()
            if name is not None:
                np.savez(name, E=self.E, psi=self.psi)
        self.name, self.states = name, {}
        self.theta, self.right, self.J = self.box.probe(q)
        X, psi = self.X, self.psi
        self.rho = X.density(psi)
        chi = X.act(X.one_body(self.right), psi) - 4*np.sum(self.right*self.rho)*psi
        e, self.w = X.response(chi)
        self.e = e - self.E

    def state(self, name):
        """Dictionary with the state psi, its density rho, the density G of two nucleons, the expectation values with Theta^dag - <Theta^dag> and J, and the energy."""
        if name in self.states:
            return self.states[name]
        X, box, n = self.X, self.box, self.A//4
        if name == "exact":
            psi = self.psi
        else:
            file = None if self.name is None else self.name.with_name(self.name.stem + "_correlated.npz")
            if file is not None and file.exists():
                psi = np.load(file)["psi"]
            else:
                # Hartree-Fock from the lowest orbitals of h, from the exact density, and from random densities, as in measure_nucleon_number.py
                rng, starts = np.random.default_rng(0), [self.rho]
                for i in range(6):
                    u = np.linalg.eigh(box.h + (20*np.diag(rng.normal(size=box.N)) if i else 0))[1][:, :n]
                    starts.append(u @ u.T)
                phi = min((hartree_fock(box.h, box.V, n, s) for s in starts), key=lambda x: x[1])[0]
                psi = min((X.correlated_state(y) for y in (phi, np.linalg.eigh(box.h)[1][:, :n])), key=lambda x: x[0])[1]
                if file is not None:
                    np.savez(file, psi=psi)
        rho = X.density(psi)
        mean = 4*np.sum(self.right*rho)
        chi = X.act(X.one_body(self.right), psi) - mean*psi
        values = [X.expectation(psi, chi), X.expectation(psi, X.act(X.one_body(self.J), psi))]
        self.states[name] = dict(psi=psi, rho=rho, G=X.expectation(psi, psi).two.real, values=values, chi=chi, mean=mean, energy=float(np.sum(psi*X.apply(psi))),
                                 overlap=float(abs(np.sum(psi*self.psi))))
        return self.states[name]


def rows(case, t, C, estimate):
    """The columns of the result for every average, from the correlator on the uniform times t and the estimate of its error."""
    reference = np.exp(-1j*np.outer(t, case.e)) @ case.w
    err = np.abs(C - reference)/case.w.sum()
    late = np.flatnonzero(err > 0.05)
    t05 = round(float(t[max(late[0] - 1, 0)]), 4) if len(late) else ""
    for eps in AVERAGES:
        S = averaged_response(case.e, case.w, W, eps)
        T, total = stopping_time(t, C, estimate, W, eps)
        error = np.abs(transform(t, C, eps) - S[:, None]).max(axis=0)/S.max()
        k = int(np.argmin(np.abs(t - T)))
        yield dict(eps=eps, strength=f"{C[0].real/case.w.sum():.4f}", T=round(T, 4), estimate=f"{total[k]/S.max():.4f}", error=f"{error[k]:.4f}", T_best=round(float(t[error.argmin()]), 4), error_best=f"{error.min():.4f}", t05=t05)


def run(args):
    out = ResultsFile(FILE, KEYS)
    base = dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1], q=" ".join(f"{x:g}" for x in args.q), dt=args.dt)
    todo = [(name, state) for state in args.states for name in args.techniques if not out.has(base | dict(technique=name, state=state, eps=AVERAGES[-1]))]
    if not todo:
        return
    start = time.time()
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    print(f"{base['box']} A={args.A} E={case.E:.2f} MeV, strength {case.w.sum():.3f}, {time.time() - start:.0f} s", flush=True)
    for name, state in todo:
        begin = time.time()
        s = case.state(state)
        for label, (t, C, estimate, info) in technique(case, s, name, args.dt, args.t_max).items():
            record = info.pop("stationary", None)
            if record is not None:
                ResultsFile(STATIONARY, ["box", "A", "g_0", "g_1", "state"]).append(dict(box=base["box"], A=args.A, g_0=args.g[0], g_1=args.g[1], state=state) | {k: f"{v:.3e}" if isinstance(v, float) else v for k, v in record.items()})
            for r in rows(case, t, C, estimate):
                row = base | dict(technique=label, state=state) | r | dict(E=round(case.E, 3), E_state=round(s["energy"], 3), overlap=round(s["overlap"], 4), growth=info.get("growth", ""),
                                                                           coefficients=info.get("coefficients", ""), step=info.get("step", ""), seconds=round(time.time() - begin, 1))
                if not out.has(row):
                    out.append(row)
                    print(*(f"{k}={row[k]}" for k in ("technique", "state", "eps", "strength", "T", "estimate", "error", "T_best", "error_best", "t05", "growth")), flush=True)


def diagnose(args):
    out, table = ResultsFile(FILE, KEYS), ResultsFile(GENERATOR, ["box", "A", "g_0", "g_1", "state", "form"])
    base = dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1])
    full = base | dict(q=" ".join(f"{x:g}" for x in args.q), dt=args.dt)
    todo = [(form, state) for state in args.states for form in args.forms if not table.has(base | dict(state=state, form=form))]
    if not todo:
        return
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    box, N, rng = case.box, case.box.N, np.random.default_rng(0)
    random = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4)
    random = random + random.transpose(1, 0, 3, 2)
    steps = round(args.t_max/args.dt)
    t = args.dt*np.arange(steps + 1)
    for form, state in todo:
        s, rank = case.state(state), int(form[0])
        P = Probe(box.h, box.V, None if form.endswith("none") else s["rho"], rank, s["G"] if form == "2:pairs" else None)
        row = base | dict(state=state, form=form, growth=round(float(growth_rate(P)[0]), 3))
        if N <= 8:
            values, all_modes, stable, weight = growing_modes(P, case.theta, s["values"], t)
            C = np.array([[x(*y) for x in s["values"]] for y in P.evolve(case.theta, args.dt, steps)])
            row |= dict(growth_dense=round(float(values.real.max()), 3), modes_above_0p01=int(np.sum(values.real > 0.01)), modes_above_1=int(np.sum(values.real > 1)), weight=f"{weight[0]:.4f}", weight_abs=f"{weight[1]:.3f}",
                        modes_check=f"{np.abs(all_modes - C).max()/abs(C[0, 0]):.1e}")
            if weight[1] > 0:
                for r in rows(case, t, stable[:, 0], error_estimate(t, stable[:, 0], stable[:, 1])):
                    new = full | dict(technique=form + "+removed", state=state) | r | dict(E=round(case.E, 3), E_state=round(s["energy"], 3), overlap=round(s["overlap"], 4), growth=0.0, coefficients=N*N + N**4, step="", seconds="")
                    if not out.has(new):
                        out.append(new)
        if rank == 2 and not form.endswith("none"):
            lam = pair_cumulant(s["G"], s["rho"]) if form == "2:pairs" else None
            evolved = [x for x in P.evolve(case.theta, args.dt, round(0.1/args.dt), round(0.1/args.dt))][-1][1]
            row |= dict(violation_random=f"{consistency(case.X, s['psi'], args.A, random, s['rho'], lam):.4f}", violation_evolved=f"{consistency(case.X, s['psi'], args.A, evolved, s['rho'], lam):.4f}")
        table.append(row)
        print(*(f"{k}={v}" for k, v in row.items()), flush=True)


def baselines(args):
    """The largest difference of the errors of the baselines from the recorded ones."""
    with open(OLD, newline="") as fh:
        old = {(r["box"], r["A"], r["g_0"], r["g_1"], r["q"], r["dt"], r["form"], r["state"], r["eps"]): r for r in csv.DictReader(fh)}
    worst, count = 0.0, 0
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            key = tuple(r[k] for k in KEYS)
            if key in old:
                d = max(abs(float(r[k]) - float(old[key][k])) for k in ("T", "estimate", "error", "error_best"))
                worst, count = max(worst, d), count + 1
                if d > 2e-4:
                    print("difference", *key, *(f"{k}: {r[k]} and {old[key][k]}" for k in ("T", "estimate", "error", "error_best")))
    print(f"{count} rows of the baselines compared, largest difference {worst:.1e}")


def summary(args):
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            print(*(r[k] for k in ("box", "A", "g_0", "g_1", "technique", "state", "eps", "strength", "T", "estimate", "error", "error_best", "t05", "growth")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("summary")
    sub.add_parser("baselines")
    s = sub.add_parser("run")
    s.add_argument("shape", type=int, nargs=3)
    s.add_argument("A", type=int)
    s.add_argument("--a", type=float, default=2.0)
    s.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
    s.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
    s.add_argument("--dt", type=float, default=0.005)
    s.add_argument("--t-max", type=float, default=1.0)
    s.add_argument("--states", nargs="+", default=["exact"])
    s.add_argument("--techniques", nargs="+", default=["1:field", "2:field", "2:pairs"])
    s.add_argument("--cache")
    s = sub.add_parser("diagnose")
    s.add_argument("shape", type=int, nargs=3)
    s.add_argument("A", type=int)
    s.add_argument("--a", type=float, default=2.0)
    s.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
    s.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
    s.add_argument("--dt", type=float, default=0.005)
    s.add_argument("--t-max", type=float, default=1.0)
    s.add_argument("--states", nargs="+", default=["exact"])
    s.add_argument("--forms", nargs="+", default=["1:field", "2:none", "2:field", "2:pairs"])
    s.add_argument("--cache")
    args = ap.parse_args()
    dict(run=run, summary=summary, baselines=baselines, diagnose=diagnose)[args.part](args)
