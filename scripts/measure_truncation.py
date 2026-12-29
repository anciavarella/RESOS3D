"""Tests of the proposed truncation methods for the evolution of the probe (TRUNCATION_PLAN.md), against the exact response in small open boxes (rlm3d/exact_box.py).

    python scripts/measure_truncation.py run NX NY NZ A [--g G_0 G_1] [--states STATE ...] [--techniques NAME ...] [--cache DIR]
    python scripts/measure_truncation.py diagnose NX NY NZ A [--states STATE ...] [--forms FORM ...] [--cache DIR]
    python scripts/measure_truncation.py helium A_FM L --q QX QY QZ [--techniques NAME ...]
    python scripts/measure_truncation.py helium-divided A_FM L --q QX QY QZ [--techniques FORM ...] [--samples N ...]
    python scripts/measure_truncation.py convergence NX NY NZ A [--cache DIR]
    python scripts/measure_truncation.py baselines
    python scripts/measure_truncation.py criteria [--eps EPS]
    python scripts/measure_truncation.py summary

The cases, the momentum, the subtraction of the elastic part, and the columns T, estimate, error, T_best, error_best, and t05 are those of measure_nucleon_number.py. Rows are appended to data/explore_truncation.csv, and runs that are
in the file are skipped. The part baselines compares the rows of the techniques 1:field, 2:field, and 2:pairs with data/explore_nucleon_number.csv.

The part diagnose (A0 of the plan) appends to data/explore_truncation_generator.csv the growth rates of the truncated generator, the weight of the modes that increase in the correlator (weight and weight_abs
are the two numbers of growing_modes in probe_truncation.py, and modes_check is the difference of the sum over the modes from the evolution), and the violation of
sum_p c^dag_p y c_p = (A - 2) y by the replacement (consistency in probe_truncation.py) for a random y and for the Y of the evolution at 0.1 MeV^-1. For 8 sites the full matrix of the generator is used, and the
correlator without the modes that increase is appended to data/explore_truncation.csv as the technique FORM+removed.

The part helium (Benchmark 3) is the part approximate of measure_response.py for the model of helium-4 in the periodic box, with the density, the correlations of two nucleons, and the expectation values of the product of
pair functions (state product) and the expectation values of the exact state with the same evolution (state exact). Rows are appended to data/explore_truncation_helium.csv, and the correlators are saved in
data/explore_truncation_helium_*.npz.

The part helium-divided is the divided evolution (A1) for the same model. The vectors Theta(s)^dag |Psi> are formed for the part of the state with the nucleus at the origin and projected on the total momentum of the probe.
The overlap is the sum over all positions, and for the product state also the average of conj(f_+(X)) f_-(X) over positions X that are sampled with the probability of the state, with f(X) the vector divided by the state.
The largest difference of the response between a batch of samples and the sum over all positions (noise_mean and noise_max for the batches) is appended to data/explore_truncation_helium_sampled.csv.

The parts helium and helium-divided use the kernels of probe_kernels.py for the rank 2. --engine, --picture, and --dtype are those of measure_response.py, and for options that are not the defaults the names of the csv files contain
_options and those of the npz files the options.

technique    FORM or FORM+OPTION+..., where FORM is a form of measure_nucleon_number.py (1:field, 2:field, 2:pairs) or of the rank 3 (3:none, 3:field, 3:pairs, 3:triples of probe_rank3.py),
             and the options are those of probe_truncation.technique. The rank 3 has the option corrected only.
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
sys.path.insert(0, str(ROOT/"scripts"))

from rlm3d.alpha_cubic import averaged_response  # noqa: E402
from rlm3d.exact_box import ExactNucleus, OpenBox  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.probe_contraction import pair_cumulant  # noqa: E402
from rlm3d.probe_cubic import ENGINES, PICTURES, Expectation, Probe, error_estimate, growth_rate, hartree_fock, stopping_time  # noqa: E402
from rlm3d.probe_rank3 import TripleProbe  # noqa: E402
from rlm3d.probe_truncation import consistency, growing_modes, technique, three_body  # noqa: E402

FILE = ROOT/"data/explore_truncation.csv"
GENERATOR = ROOT/"data/explore_truncation_generator.csv"
STATIONARY = ROOT/"data/explore_truncation_stationary.csv"
HELIUM = ROOT/"data/explore_truncation_helium.csv"
CONVERGENCE = ROOT/"data/explore_truncation_convergence.csv"
HELIUM_SAMPLED = ROOT/"data/explore_truncation_helium_sampled.csv"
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
        # for more than 5e7 elements the vectors are stored by their elements with sorted indices, and complex vectors of all elements are not formed
        self.large = self.X.D**4 > 5e7
        if name is not None and name.exists():
            with np.load(name) as f:
                self.E, self.psi = float(f["E"]), f["psi"]
        else:
            self.E, self.psi = self.X.ground_state_symmetric() if self.large else self.X.ground_state()
            if name is not None:
                np.savez(name, E=self.E, psi=self.psi)
        self.name, self.states = name, {}
        self.theta, self.right, self.J = self.box.probe(q)
        X, psi = self.X, self.psi
        self.rho = X.density(psi)
        mean = 4*np.sum(self.right*self.rho)
        if not self.large:
            chi = X.act(X.one_body(self.right), psi) - mean*psi
            e, self.w = X.response(chi)
        else:
            file = None if name is None else name.with_name(name.stem + "_response.npz")
            if file is not None and file.exists():
                with np.load(file) as f:
                    e, self.w = f["e"], f["w"]
            else:
                keep = X.symmetric_part()[0]
                M = X.one_body(self.right)
                chi = (X.act(M.real, psi) - mean.real*psi).ravel()[keep] + 1j*(X.act(M.imag, psi) - mean.imag*psi).ravel()[keep]
                e, self.w = X.response_symmetric(chi)
                if file is not None:
                    np.savez(file, e=e, w=self.w)
        self.e = e - self.E

    def _expectation(self, psi, M, mean=0.0):
        """The Expectation for the state psi at the left and (sum M c^dag c - mean) psi at the right, from the real and the imaginary part of the right state for a large case."""
        X = self.X
        M = X.one_body(M)
        if not self.large:
            return X.expectation(psi, X.act(M, psi) - mean*psi)
        parts = [X.expectation(psi, X.act(m, psi) - c*psi) for m, c in ((M.real, np.real(mean)), (M.imag, np.imag(mean)))]
        return Expectation(parts[0].one + 1j*parts[1].one, parts[0].two + 1j*parts[1].two)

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
        chi = None if self.large else X.act(X.one_body(self.right), psi) - mean*psi
        values = [self._expectation(psi, self.right, mean), self._expectation(psi, self.J)]
        file = None if self.name is None else self.name.with_name(self.name.stem + f"_{name}_three_{'_'.join(f'{x:g}' for x in self.q)}.npz")
        self.states[name] = dict(file=file, psi=psi, rho=rho, G=X.expectation(psi, psi).two.real, values=values, chi=chi, mean=mean, energy=float(np.sum(psi*X.apply(psi))),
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
        if rank == 3:
            # for the rank 3 only the estimate of the growth rate from the norm of a random operator
            kind = ("none", "field", "pairs", "triples").index(form[2:])
            if kind > 2:
                three_body(case, s, True)
            P = TripleProbe(box.h, box.V, s["rho"] if kind else None, s["G"] if kind > 1 else None, s["T"] if kind > 2 else None)
            row = base | dict(state=state, form=form, growth=round(float(growth_rate(P, tau=0.05, power=2.0)[0]), 3)) | dict.fromkeys(DIAGNOSTICS, "")
            table.append(row)
            print(*(f"{k}={v}" for k, v in row.items()), flush=True)
            continue
        P = Probe(box.h, box.V, None if form.endswith("none") else s["rho"], rank, s["G"] if form == "2:pairs" else None)
        row = base | dict(state=state, form=form, growth=round(float(growth_rate(P)[0]), 3)) | dict.fromkeys(DIAGNOSTICS, "")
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


def helium(args):
    from measure_response import nucleus, options, transform as cut
    from rlm3d.alpha_cubic import jastrow_state
    from rlm3d.io import save_new
    from rlm3d.probe_cubic import NucleusResponse, localized
    chosen, end, tag, columns = options(args)
    out = ResultsFile(HELIUM.with_name(f"{HELIUM.stem}{end}.csv"), ["a", "L", "q", "width", "dt", "technique", "state", "eps", *columns])
    base = columns | dict(a=args.a, L=args.L, q="".join(map(str, args.q)), width=args.width, dt=args.dt)
    names = [x for x in args.techniques if not out.has(base | dict(technique=x, state="exact", eps=AVERAGES[-1]))]
    if not names:
        return
    X, E, f, e, w = nucleus(args)
    E_J, g, _, _ = jastrow_state(X)
    n, N = round(args.t_max/args.dt), X.p.n_sites
    t = args.dt*np.arange(n + 1)
    R = NucleusResponse(X, g, args.q, args.width, others=dict(true=f), options=chosen)
    # the density of two nucleons of the part of the product state with the nucleus at the origin, as for the density of one nucleon in NucleusResponse
    x = localized(X.p, X.full(g), args.width).reshape(N*N, -1)
    G = (12*(x @ x.T)/np.sum(x**2)).reshape((N,)*4)
    del x
    print(f"E = {E:.2f} MeV, product state {E_J:.2f} MeV with the overlap {np.sum(f*g):.4f}", flush=True)
    for name in names:
        start, form = time.time(), name.split("+")[0]
        P = Probe(R.h, X.V, R.rho, int(form[0]), G if form == "2:pairs" else None, **chosen)
        C = {k: [] for k in R.values}
        for y in P.evolve(R.theta, args.dt, n):
            for k, v in R.values.items():
                C[k].append([z(*y) for z in v])
        C = {k: np.array(v) for k, v in C.items()}
        file = ROOT/f"data/explore_truncation_helium_a{args.a:g}_L{args.L}_q{base['q']}_w{args.width:g}_dt{args.dt:g}_{name.replace(':', '')}{tag}.npz"
        if not file.exists():
            save_new(file, t=t, product=C["exact"], true=C["true"], energies=e, weights=w)
        for state, c in (("product", C["exact"]), ("exact", C["true"])):
            estimate = error_estimate(t, c[:, 0], c[:, 1])
            for label, corr, est in ((name, c[:, 0], estimate), (name + "+corrected", c[:, 0] + estimate, -estimate)):
                for eps in AVERAGES:
                    S = averaged_response(e, w, W, eps)
                    T, total = stopping_time(t, corr, est, W, eps)
                    error = np.array([np.abs(cut(t, corr, z, eps) - S).max() for z in t[1:]])/S.max()
                    k = round(T/args.dt)
                    row = base | dict(technique=label, state=state, eps=eps, E=round(E, 3), E_state=round(E_J if state == "product" else E, 3), strength=f"{corr[0].real/w.sum():.4f}", T=round(T, 4),
                                      estimate=f"{total[k]/S.max():.4f}", error=f"{error[k - 1]:.4f}", T_best=round(float(t[1 + np.argmin(error)]), 4), error_best=f"{error.min():.4f}", seconds=round(time.time() - start, 1))
                    out.append(row)
                    print(*(f"{z}={row[z]}" for z in ("technique", "state", "eps", "strength", "T", "estimate", "error", "T_best", "error_best")), flush=True)


def helium_divided(args):
    """The divided evolution (A1) for helium-4 in the periodic box, with the overlaps from the sum over all positions and from sampled positions."""
    from measure_response import nucleus, options, transform as cut
    from rlm3d.alpha_cubic import jastrow_state
    from rlm3d.io import save_new
    from rlm3d.probe_cubic import NucleusResponse, localized
    from rlm3d.probe_truncation import adjoint, apply_distinct, from_overlaps, momentum_part
    chosen, end, tag, columns = options(args)
    out = ResultsFile(HELIUM.with_name(f"{HELIUM.stem}{end}.csv"), ["a", "L", "q", "width", "dt", "technique", "state", "eps", *columns])
    noise = ResultsFile(HELIUM_SAMPLED.with_name(f"{HELIUM_SAMPLED.stem}{end}.csv"), ["a", "L", "q", "width", "dt", "technique", "state", "samples", "eps", *columns])
    base = columns | dict(a=args.a, L=args.L, q="".join(map(str, args.q)), width=args.width, dt=args.dt)
    names = [x + "+divided" for x in args.techniques if not out.has(base | dict(technique=x + "+divided", state="exact", eps=AVERAGES[-1]))]
    if not names:
        return
    X, E, f, e, w = nucleus(args)
    E_J, g, _, _ = jastrow_state(X)
    p, N, steps = X.p, X.p.n_sites, round(args.t_max/args.dt/2)
    t = args.dt*np.arange(2*steps + 1)
    R = NucleusResponse(X, g, args.q, args.width, two=False)
    full = {"product": X.full(g), "exact": X.full(f)}
    local = {k: localized(p, v, args.width) for k, v in full.items()}
    x = local["product"].reshape(N*N, -1)
    G = (12*(x @ x.T)/np.sum(x**2)).reshape((N,)*4)
    del x
    # positions with the probability local psi/Z for the product state, which is positive
    rng, largest = np.random.default_rng(1), max(args.samples)
    weight = (local["product"]*full["product"]).ravel()
    Z = weight.sum()
    chosen = rng.choice(len(weight), size=largest, p=weight/Z)
    del weight
    c = np.array(p.coordinates())
    place = np.array(np.unravel_index(chosen, (N,)*4))
    relative = [((c[place[i]] - c[place[0]]) % p.L) @ np.array([p.L**2, p.L, 1]) for i in range(1, 4)]
    wave = np.exp(2j*np.pi*(c[place[0]] @ np.array(args.q))/p.L)
    for name in names:
        start, form = time.time(), name.split("+")[0]
        P = Probe(R.h, X.V, R.rho, int(form[0]), G if form == "2:pairs" else None, **chosen)
        parts = {(k, sign): np.zeros((steps + 1, N, N, N), complex) for k in local for sign in (1, -1)}
        ratios = {sign: np.zeros((steps + 1, largest), complex) for sign in (1, -1)}
        for sign in (1, -1):
            for i, y in enumerate(P.evolve(R.theta, sign*args.dt, steps)):
                for k in local:
                    v = apply_distinct(*adjoint(*y), local[k])
                    parts[k, sign][i] = momentum_part(p, v, args.q)
                    if k == "product":
                        # f(X) of the plan: the vector at the sampled positions divided by the state
                        ratios[sign][i] = v.ravel()[chosen]/local[k].ravel()[chosen] if sign == 1 else N*wave*parts[k, sign][i][tuple(relative)]/full[k].ravel()[chosen]
        C = {}
        for k in local:
            a, b = parts[k, 1].reshape(steps + 1, -1), parts[k, -1].reshape(steps + 1, -1)
            C[k] = from_overlaps(N**3*(a.conj() @ b.T))
        file = ROOT/f"data/explore_truncation_helium_a{args.a:g}_L{args.L}_q{base['q']}_w{args.width:g}_dt{args.dt:g}_{name.replace(':', '')}{tag}.npz"
        if not file.exists():
            save_new(file, t=t, product=C["product"][0], true=C["exact"][0], estimate_product=C["product"][1], estimate_true=C["exact"][1], energies=e, weights=w)
        times = {}
        for state, (corr, est) in C.items():
            for eps in AVERAGES:
                S = averaged_response(e, w, W, eps)
                T, total = stopping_time(t, corr, est, W, eps)
                error = np.array([np.abs(cut(t, corr, z, eps) - S).max() for z in t[1:]])/S.max()
                k = round(T/args.dt)
                times[state, eps] = T
                row = base | dict(technique=name, state=state, eps=eps, E=round(E, 3), E_state=round(E_J if state == "product" else E, 3), strength=f"{corr[0].real/w.sum():.4f}", T=round(T, 4),
                                  estimate=f"{total[k]/S.max():.4f}", error=f"{error[k - 1]:.4f}", T_best=round(float(t[1 + np.argmin(error)]), 4), error_best=f"{error.min():.4f}", seconds=round(time.time() - start, 1))
                out.append(row)
                print(*(f"{z}={row[z]}" for z in ("technique", "state", "eps", "strength", "T", "estimate", "error", "T_best", "error_best")), flush=True)
        # the statistical error of the response for batches of sampled positions, against the sum over all positions
        m = np.arange(2*steps + 1)
        for n in sorted(args.samples):
            for eps in AVERAGES:
                S, T = averaged_response(e, w, W, eps), times["product", eps]
                exact = cut(t, C["product"][0], T, eps)
                found = []
                for b in range(largest//n):
                    use = slice(b*n, (b + 1)*n)
                    corr = N*Z*np.array([np.mean(ratios[1][(k + 1)//2, use].conj()*ratios[-1][k//2, use]) for k in m])
                    found.append(np.abs(cut(t, corr, T, eps) - exact).max()/S.max())
                row = base | dict(technique=name, state="product", samples=n, eps=eps, batches=len(found), T=round(T, 4), noise_mean=f"{np.mean(found):.4f}", noise_max=f"{np.max(found):.4f}")
                noise.append(row)
                print(*(f"{z}={row[z]}" for z in ("technique", "samples", "eps", "batches", "T", "noise_mean", "noise_max")), flush=True)


def convergence(args):
    """The difference of the response between consecutive ranks as an indicator of the error, against the true error (asked for by Anthony on 2026-12-28).

    The steps are from the rank 1 with the field to the rank 2 with lambda, and from there to the rank 2 with the operators of rank 3 with two nucleons at fixed sites (A4, for 8 sites) and to the full rank 3 with lambda
    (3:pairs, up to 12 sites). For each step, change is the largest difference of the two
    responses at the last time of the rule of the higher rank, divided by the largest value of the response of the higher rank, so that it does not use the exact result. error is the true error of the higher rank at
    this time. Rows are appended to data/explore_truncation_convergence.csv.
    """
    out = ResultsFile(CONVERGENCE, ["box", "A", "g_0", "g_1", "state", "step", "eps"])
    base = dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1], state=args.states[0])
    steps = [("1:field", "2:pairs")] + ([("2:pairs", "2:pairs+class")] if np.prod(args.shape) <= 8 else []) + ([("2:pairs", "3:pairs")] if np.prod(args.shape) <= 12 else [])
    steps = [x for x in steps if not out.has(base | dict(step=f"{x[0]} to {x[1]}", eps=AVERAGES[-1]))]
    if not steps:
        return
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    s = case.state(args.states[0])
    found = {name: technique(case, s, name, args.dt, args.t_max, growth=False)[name] for name in sorted({x for pair in steps for x in pair})}
    for low, high in steps:
        t, C, estimate, _ = found[high]
        for eps in AVERAGES:
            S = averaged_response(case.e, case.w, W, eps)
            T, _ = stopping_time(t, C, estimate, W, eps)
            k = int(np.argmin(np.abs(t - T)))
            a, b = transform(t, found[low][1], eps)[:, k], transform(t, C, eps)[:, k]
            row = base | dict(step=f"{low} to {high}", eps=eps, T=round(T, 4), change=f"{np.abs(a - b).max()/np.abs(b).max():.4f}", error=f"{np.abs(b - S).max()/S.max():.4f}", error_lower=f"{np.abs(a - S).max()/S.max():.4f}")
            out.append(row)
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


DIAGNOSTICS = ["growth_dense", "modes_above_0p01", "modes_above_1", "weight", "weight_abs", "modes_check", "violation_random", "violation_evolved"]
CASES = [("2x2x2", "4"), ("3x2x2", "4"), ("2x2x2", "8"), ("3x2x2", "8"), ("2x2x2", "12"), ("2x2x2", "16")]


def criteria(args):
    """The errors of every technique on Benchmark 1 in percent at the time of the rule, with the smallest error in parentheses, and the criteria of TRUNCATION_PLAN.md that follow from the file.

    reduces    the number of the four cases with 8 to 16 nucleons with an error below that of 2:pairs at 10 MeV, and whether the error for 4 nucleons is not larger by more than 1 percent
    state      criterion 3, the error for 16 nucleons with the approximate state divided by that with the exact state
    A          criterion 4, whether the error does not increase from 8 to 12 to 16 nucleons on 8 sites
    time       criterion 5, the largest ratio of the error to the smallest error for the cases of Benchmark 1
    """
    with open(FILE, newline="") as fh:
        data = [r for r in csv.DictReader(fh) if r["g_0"] == str(args.g[0]) and r["eps"] == str(args.eps)]
    table = {}
    for r in data:
        table.setdefault(r["technique"], {})[r["box"], r["A"], r["state"]] = r
    reference = table["2:pairs"]
    print("technique | " + " | ".join(f"({a}, {b})" for b, a in CASES) + " | reduces | state | A | time | growth")
    for name, rows in table.items():
        get = lambda case, state="exact", key="error": float(rows[(*case, state)][key]) if (*case, state) in rows and rows[(*case, state)][key] != "" else None
        cells = ["-" if get(c) is None else f"{100*get(c):.1f} ({100*get(c, key='error_best'):.1f})" for c in CASES]
        large = [c for c in CASES[2:] if get(c) is not None]
        below = sum(get(c) < float(reference[(*c, "exact")]["error"]) for c in large)
        small = all(get(c) is not None and get(c) <= float(reference[(*c, "exact")]["error"]) + 0.01 for c in CASES[:2])
        reduces = f"{below} of {len(large)}, {'yes' if small else 'no'}" if large else "-"
        state = f"{get(CASES[5], 'correlated')/get(CASES[5]):.2f}" if get(CASES[5], "correlated") is not None and get(CASES[5]) is not None else "-"
        e = [get(c) for c in (CASES[2], CASES[4], CASES[5])]
        rise = "-" if None in e else "no" if e[0] < e[1] < e[2] else "yes"
        ratios = [get(c)/get(c, key="error_best") for c in CASES if get(c) is not None and get(c, key="error_best")]
        growth = [float(rows[k]["growth"]) for k in rows if rows[k]["growth"] not in ("", None)]
        print(name, *cells, reduces, state, rise, f"{max(ratios):.2f}" if ratios else "-", f"{min(growth):g} to {max(growth):g}" if growth else "-", sep=" | ")


def summary(args):
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            print(*(r[k] for k in ("box", "A", "g_0", "g_1", "technique", "state", "eps", "strength", "T", "estimate", "error", "error_best", "t05", "growth")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    sub.add_parser("summary")
    s = sub.add_parser("criteria")
    s.add_argument("--eps", type=int, default=10)
    s.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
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
    s = sub.add_parser("convergence")
    s.add_argument("shape", type=int, nargs=3)
    s.add_argument("A", type=int)
    s.add_argument("--a", type=float, default=2.0)
    s.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
    s.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
    s.add_argument("--dt", type=float, default=0.005)
    s.add_argument("--t-max", type=float, default=1.0)
    s.add_argument("--states", nargs="+", default=["exact"])
    s.add_argument("--cache")
    s = sub.add_parser("helium")
    s.add_argument("a", type=float)
    s.add_argument("L", type=int)
    s.add_argument("--q", type=int, nargs=3, default=[0, 0, 1])
    s.add_argument("--techniques", nargs="+", default=["1:field", "2:field", "2:pairs"])
    s.add_argument("--dt", type=float, default=0.01)
    s.add_argument("--t-max", type=float, default=0.6)
    s.add_argument("--width", type=float, default=2.0)
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--engine", choices=ENGINES, default="auto")
    s.add_argument("--picture", choices=PICTURES, default="interaction")
    s.add_argument("--dtype", choices=["complex128", "complex64"], default="complex128")
    s = sub.add_parser("helium-divided")
    s.add_argument("a", type=float)
    s.add_argument("L", type=int)
    s.add_argument("--q", type=int, nargs=3, default=[0, 0, 1])
    s.add_argument("--techniques", nargs="+", default=["2:pairs"])
    s.add_argument("--samples", type=int, nargs="+", default=[1000, 10000, 100000])
    s.add_argument("--dt", type=float, default=0.01)
    s.add_argument("--t-max", type=float, default=0.6)
    s.add_argument("--width", type=float, default=2.0)
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--engine", choices=ENGINES, default="auto")
    s.add_argument("--picture", choices=PICTURES, default="interaction")
    s.add_argument("--dtype", choices=["complex128", "complex64"], default="complex128")
    args = ap.parse_args()
    {"run": run, "summary": summary, "criteria": criteria, "baselines": baselines, "diagnose": diagnose, "helium": helium, "convergence": convergence, "helium-divided": helium_divided}[args.part](args)
