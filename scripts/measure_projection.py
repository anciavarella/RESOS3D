"""Truncated evolution of the probe with the metric of the nucleus (Part 1 of CLOSURE_PLAN.md, rlm3d/probe_projection.py), against the exact response.

    python scripts/measure_projection.py run NX NY NZ A [--sets SET ...] [--states STATE ...] [--cache DIR]
    python scripts/measure_projection.py noise NX NY NZ A [--sets SET ...] [--states STATE ...] [--samples N ...] [--seeds N] [--cache DIR]
    python scripts/measure_projection.py helium A_FM L --q QX QY QZ [--sets SET ...] [--states STATE ...]
    python scripts/measure_projection.py limit NX NY NZ A [--states STATE ...] [--cache DIR]
    python scripts/measure_projection.py spectators NX NY NZ A [--orders 1 2] [--states STATE ...] [--cache DIR]
    python scripts/measure_projection.py metric NX NY NZ A [--states STATE ...] [--cache DIR]
    python scripts/measure_projection.py rank3 NX NY NZ A [--forms 3:field 3:pairs] [--cache DIR]
    python scripts/measure_projection.py criteria [--eps EPS]
    python scripts/measure_projection.py summary

The cases, the interaction, the momentum, the grid of w, and the definition of the error are those of measure_truncation.py. The part run appends to data/explore_closure.csv.

set, generator  the kept operators (P1, P2n, P2, P3) and the form of K (hamiltonian or commutator)
T, error        last time t_max and the error of the response at this time, in units of the largest exact value
error_1         error at 1.0 MeV^-1
error_inf       error at infinite time from the frequencies, for the generator hamiltonian
estimate        bound of the error of the response from the integral of the residual r, with |C| <= C(0), in the same units. It is a bound only for an eigenstate
t05, t05_bound  largest times for which the error of C(t) and its bound from the residual are below 5 percent of C(0)
residual        integral of r up to T divided by the norm of Theta^dag |Psi>
change          largest difference of the response from that of P1 at the time T, divided by the largest value of the response
coefficients    number of operators, and independent is the number of eigenvalues of S that are kept, of the states of the symmetric space without |Psi>
gap             smallest eigenvalue of S that is kept and largest one that is removed, in units of the largest one
growth          largest rate of a mode that increases, in MeV
largest         largest frequency in MeV
step            seconds for one step of the Runge-Kutta method

The part limit gives the error for a complete set of operators (set all), i.e. for the exact evolution of Theta^dag |Psi> with H - E for the given state, from a Lanczos recursion. It is caused by the state alone. With helium the same row is
written for the sets if --limit is given. error is then the error at infinite time.

The part spectators is Part 2 of the plan, the evolution with the positions of the other nucleons fixed (rlm3d/probe_spectator.py), in the sets spectator:1 and spectator:2 for one and two moving nucleons.

The part metric is Part 3 of the plan, in which the generator of the rank 2 with lambda (Probe) is replaced by its part that is Hermitian in the exact metric of the operators of rank 1 and 2, in the set rank2:metric. The set rank2:exact is the
projection for the same operators, as a check. It is possible for 4 and 8 nucleons on 8 sites.

The part rank3 is Part 4 of the plan, the full rank 3 without its own interaction (separate=True in rlm3d/probe_rank3.py), in the sets 3:field+separate and 3:pairs+separate. T is the time of the rule stopping_time up to 1.0 MeV^-1 and estimate that of the
rule, as for the recorded values of the full rank 3 in data/explore_truncation.csv.

The part noise draws positions from the guiding density psi^2/2 + sum_i b_i^2/(2 sum_i |b_i|^2) and appends the errors for the matrices from the samples to data/explore_closure_noise.csv. The energy of the state is taken from the same samples.
Every operator is multiplied by S_ii^(-1/2) before the cutoff of S is applied. rule is fixed:X for the relative cutoff X, or noise:X, for which an eigenvalue is kept if it is larger than X times its statistical error from 10 parts of the
samples. form is symmetric, for (K + K^T)/2, or right, for the K in which H - E acts on the right vector only.

The part helium is the model of helium-4 in the periodic box with operators of momentum q (rlm3d/projected_alpha.py) and appends to data/explore_closure_helium.csv. The correlators of
the generator hamiltonian are saved in data/explore_closure_helium_*.npz.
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

from measure_truncation import AVERAGES, W, Case, transform  # noqa: E402
from rlm3d.alpha_cubic import averaged_response  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.probe_projection import CUT, GENERATORS, SETS, OperatorVectors, ProjectedProbe, SymmetricSpace, generators, operators  # noqa: E402

FILE = ROOT/"data/explore_closure.csv"
NOISE = ROOT/"data/explore_closure_noise.csv"
HELIUM = ROOT/"data/explore_closure_helium.csv"


def spectral(e, w, eps):
    """The transform of sum_n w_n exp(-i e_n t) to infinite time, for real or complex frequencies."""
    return np.array([np.sum(w*1j/np.pi/(x + 1j*eps - e)).real for x in W])


def base_row(args):
    return dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1], q=" ".join(f"{x:g}" for x in args.q), dt=args.dt)


def bounded_error(t, bound, C0, eps):
    """The largest error of S(w) that follows from |delta C(t)| <= min(bound, 2 C0) up to the last time and from |C| <= C0 after it."""
    x = np.exp(-eps*t)*np.minimum(bound, 2*C0)
    return (np.sum((x[1:] + x[:-1])/2)*(t[1] - t[0]) + C0*np.exp(-eps*t[-1])/eps)/np.pi


def show(x):
    """A number with four decimals, or with four digits if it is large."""
    return f"{x:.4f}" if abs(x) < 1e3 else f"{x:.3e}"


def record(e, w, probe, theta, t, thetas, residual, first):
    """The columns of the result for every average. (e, w) is the exact response, residual the pair of times and r or None, and first the dictionary in which the response of P1 is stored for each average."""
    C, reference = probe.correlator(thetas, theta), np.exp(-1j*np.outer(t, e)) @ w
    C0 = C[0].real
    late = lambda x: np.flatnonzero(x > 0.05*w.sum())
    last = lambda times, x: round(float(times[max(late(x)[0] - 1, 0)]), 4) if len(late(x)) else ""
    common = dict(strength=show(C0/w.sum()), t05=last(t, np.abs(C - reference)))
    if residual is not None:
        s, r = residual
        bound = np.concatenate([[0], np.cumsum((r[1:] + r[:-1])/2*(s[1] - s[0]))])*np.sqrt(C0)
        common |= dict(t05_bound=last(s, bound), residual=show(bound[-1]/C0))
    y, v = probe.response(theta)
    for eps in AVERAGES:
        S = averaged_response(e, w, W, eps)
        now = transform(t, C, eps)
        error = np.abs(now - S[:, None]).max(axis=0)/S.max()
        k = int(np.argmin(np.abs(t - 1.0)))
        first.setdefault(eps, now[:, -1])
        yield dict(eps=eps, T=round(float(t[-1]), 4), error=show(error[-1]), error_1=show(error[k]), error_inf=show(np.abs(spectral(y, v, eps) - S).max()/S.max()) if probe.hermitian else "",
                   T_best=round(float(t[error.argmin()]), 4), error_best=show(error.min()), estimate=show(bounded_error(s, bound, C0, eps)/S.max()) if residual is not None else "",
                   change=show(np.abs(now[:, -1] - first[eps]).max()/np.abs(now[:, -1]).max()), **common)


def step_time(probe, theta):
    start = time.time()
    list(probe.evolve(theta, 1e-4, 20, 20, method="rk4"))
    return f"{(time.time() - start)/20:.1e}"


ORDER = ["strength", "T", "error", "error_1", "error_inf", "T_best", "error_best", "estimate", "change", "t05", "t05_bound", "residual"]


def report(row, *names):
    print(*(f"{k}={row[k]}" for k in ("set", "generator", "state", "eps", *names)), flush=True)


def run(args):
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "dt", "set", "generator", "state", "eps"])
    base = base_row(args)
    todo = [(state, name) for state in args.states for name in args.sets if not all(out.has(base | dict(set=name, generator=g, state=state, eps=AVERAGES[-1])) for g in GENERATORS)]
    if not todo:
        return
    start = time.time()
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    space = SymmetricSpace(case.X)
    print(f"{base['box']} A={args.A} E={case.E:.3f} MeV, {space.dim} symmetric states, {time.time() - start:.0f} s", flush=True)
    t = args.dt*np.arange(round(args.t_max/args.dt) + 1)
    for state in args.states:
        names = [n for n in args.sets if (state, n) in todo]
        if not names:
            continue
        begin, s = time.time(), case.state(state)
        # the matrices of the largest set contain those of the others
        largest = max(names, key=SETS.index)
        ops = operators(largest, case.box.x)
        V = OperatorVectors(space, s["psi"], ops)
        m = V.matrices(args.chunk)
        build, place = time.time() - begin, {o: i for i, o in enumerate(ops)}
        print(f"{state}: {len(ops)} operators, asymmetry of K {m['asymmetry']:.1e}, {build:.0f} s", flush=True)
        first = {g: {} for g in GENERATORS}
        for name in sorted({"P1", *names}, key=SETS.index):
            sub = operators(name, case.box.x)
            S, K = generators(m, [place[o] for o in sub])
            theta = np.zeros(len(sub), complex)
            theta[:case.box.N**2] = case.theta.ravel()
            vectors = OperatorVectors(space, s["psi"], sub)
            for g in GENERATORS:
                P = ProjectedProbe(S, K[g], args.cut)
                every = 2
                thetas = np.array(list(P.evolve(theta, args.dt, len(t) - 1)))
                # for a generator with growing modes the residual is not a bound and is not computed
                residual = None if args.no_residual or (g == "commutator" and state != "exact") or name not in names else (t[::every], vectors.residual(P, thetas[::every]))
                for r in record(case.e, case.w, P, theta, t, thetas, residual, first[g]):
                    row = base | dict(set=name, generator=g, state=state) | {k: r.get(k, "") for k in ["eps", *ORDER]} | dict(
                        E=round(case.E, 3), E_state=round(s["energy"], 3), overlap=round(s["overlap"], 4), growth=round(P.growth(), 3), largest=round(float(np.abs(P.levels[0]).max()), 1), coefficients=len(sub),
                        independent=P.rank, states=space.dim - 1, cut=args.cut, gap=f"{P.gap[0]:.1e} {P.gap[1]:.1e}", step=step_time(P, theta), seconds=round(build, 1))
                    if name in names and not out.has(row):
                        out.append(row)
                        report(row, "independent", "growth", *ORDER[2:])


def limit_rows(e, w, y, v):
    """The errors at infinite time of the response with the energies y and the strengths v."""
    for eps in AVERAGES:
        S = averaged_response(e, w, W, eps)
        error = show(np.abs(averaged_response(y, v, W, eps) - S).max()/S.max())
        yield dict.fromkeys(ORDER, "") | dict(eps=eps, strength=show(v.sum()/w.sum()), error=error, error_inf=error)


def limit(args):
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "dt", "set", "generator", "state", "eps"])
    base = base_row(args)
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    for state in args.states:
        start, s = time.time(), case.state(state)
        y, v = case.X.response(s["chi"])
        for r in limit_rows(case.e, case.w, y - s["energy"], v):
            row = base | dict(set="all", generator="hamiltonian", state=state) | {k: r[k] for k in ["eps", *ORDER]} | dict(E=round(case.E, 3), E_state=round(s["energy"], 3), overlap=round(s["overlap"], 4), growth=0.0, largest="", coefficients="",
                                                                                                          independent="", states=len(case.X.symmetric_part()[0]) - 1, cut="", gap="", step="", seconds=round(time.time() - start, 1))
            if not out.has(row):
                out.append(row)
                report(row, "strength", "error")


def plain_rows(e, w, t, C):
    """The columns of the result for a correlator that is not obtained from a ProjectedProbe."""
    err = np.abs(C - np.exp(-1j*np.outer(t, e)) @ w)
    late = np.flatnonzero(err > 0.05*w.sum())
    for eps in AVERAGES:
        S = averaged_response(e, w, W, eps)
        error = np.abs(transform(t, C, eps) - S[:, None]).max(axis=0)/S.max()
        yield dict.fromkeys(ORDER, "") | dict(eps=eps, strength=show(C[0].real/w.sum()), T=round(float(t[-1]), 4), error=show(error[-1]), error_1=show(error[int(np.argmin(np.abs(t - 1.0)))]), T_best=round(float(t[error.argmin()]), 4),
                                              error_best=show(error.min()), t05=round(float(t[max(late[0] - 1, 0)]), 4) if len(late) else "")


def plain_row(case, s, start, **values):
    """The other columns of data/explore_closure.csv for a method without a metric."""
    return dict(E=round(case.E, 3), E_state=round(s["energy"], 3), overlap=round(s["overlap"], 4), growth="", largest="", coefficients="", independent="", states=len(case.X.symmetric_part()[0]) - 1, cut="", gap="", step="",
                seconds=round(time.time() - start, 1)) | values


def spectators(args):
    from rlm3d.probe_spectator import SpectatorProbe
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "dt", "set", "generator", "state", "eps"])
    base = base_row(args)
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    t = args.dt*np.arange(round(args.t_max/args.dt) + 1)
    for state in args.states:
        s = case.state(state)
        P = SpectatorProbe(case.X, s["psi"], s["chi"])
        for order in args.orders:
            start = time.time()
            C = P.correlator(np.diag(case.theta), t, order)
            for r in plain_rows(case.e, case.w, t, C):
                row = base | dict(set=f"spectator:{order}", generator="", state=state) | {k: r[k] for k in ["eps", *ORDER]} | plain_row(case, s, start, growth=0.0)
                if not out.has(row):
                    out.append(row)
                    report(row, "strength", "error", "error_1", "T_best", "error_best", "t05")


def metric(args):
    from rlm3d.probe_cubic import Probe, generator_matrix
    from rlm3d.probe_projection import hermitian_part, rank_two_vectors
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "dt", "set", "generator", "state", "eps"])
    base = base_row(args)
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    space, box = SymmetricSpace(case.X), case.box
    t = args.dt*np.arange(round(args.t_max/args.dt) + 1)
    for state in args.states:
        start, s = time.time(), case.state(state)
        B = rank_two_vectors(space, s["psi"])
        S = B.T @ B
        theta = np.zeros(len(S), complex)
        theta[:box.N**2] = case.theta.ravel()
        forms = {"rank2:metric": lambda: hermitian_part(S, generator_matrix(Probe(box.h, box.V, s["rho"], 2, s["G"]))), "rank2:exact": lambda: B.T @ (space.H @ B - s["energy"]*B)}
        for name, form in forms.items():
            P = ProjectedProbe(S, form(), args.cut)
            y, v = P.response(theta)
            for r in record(case.e, case.w, P, theta, t, np.array(list(P.evolve(theta, args.dt, len(t) - 1))), None, {}):
                row = base | dict(set=name, generator="hamiltonian", state=state) | {k: r.get(k, "") for k in ["eps", *ORDER]} | plain_row(case, s, start, growth=0.0, largest=round(float(np.abs(y).max()), 1), coefficients=len(S), independent=P.rank, cut=args.cut,
                                                                                                                                            gap=f"{P.gap[0]:.1e} {P.gap[1]:.1e}")
                row["change"] = ""
                if not out.has(row):
                    out.append(row)
                    report(row, "independent", "error", "error_1", "error_inf", "T_best", "error_best", "t05", "largest")


def rank3(args):
    from measure_truncation import rows
    from rlm3d.probe_cubic import error_estimate, growth_rate
    from rlm3d.probe_rank3 import TripleProbe
    from rlm3d.probe_truncation import three_body
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "dt", "set", "generator", "state", "eps"])
    base = base_row(args)
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    steps = round(1.0/args.dt)
    t = args.dt*np.arange(steps + 1)
    for state in args.states:
        s = case.state(state)
        three_body(case, s, False)
        for form in args.forms:
            start = time.time()
            P = TripleProbe(case.box.h, case.box.V, s["rho"], s["G"] if form == "3:pairs" else None, separate=True)
            C = np.array([[x(*y) for x in s["values"]] for y in P.evolve(case.theta, args.dt, steps)])
            step, growth = (time.time() - start)/steps, float(growth_rate(P, tau=0.05, power=2.0)[0])
            for r in rows(case, t, C[:, 0], error_estimate(t, C[:, 0], C[:, 1])):
                row = base | dict(set=form + "+separate", generator="", state=state) | {k: r.get(k, "") for k in ["eps", *ORDER]} | plain_row(case, s, start, growth=round(growth, 3), coefficients=sum(case.box.N**k for k in (2, 4, 6)), step=f"{step:.1e}")
                if not out.has(row):
                    out.append(row)
                    report(row, "strength", "T", "estimate", "error", "T_best", "error_best", "t05", "growth")


def sampled_matrices(V, images, weights, use):
    """The dictionary of the averages over the samples with the weights for every configuration, without normalization."""
    n = len(use)
    out = dict(S=np.zeros((n, n)), K=np.zeros((n, n)), o=np.zeros(n), a=np.zeros(n), h=np.zeros(n), Z=0.0, d=0.0)
    chosen = np.flatnonzero(weights)
    for lo in range(0, len(chosen), 20000):
        R = chosen[lo:lo + 20000]
        w = np.sqrt(weights[R])[:, None]
        B, H, p, g = w*V.block(R, use), w*images[R][:, use], w[:, 0]*V.psi[R], w[:, 0]*V.defect[R]
        for k, x in (("S", B.T @ B), ("K", B.T @ H), ("o", B.T @ p), ("a", B.T @ g), ("h", H.T @ p), ("Z", p @ p), ("d", p @ g)):
            out[k] += x
    return out


def centered(m):
    """S and K without the component along |Psi>, with the norm and the energy of the state from the same samples."""
    Z, d = m["Z"], m["d"]/m["Z"]
    o = m["o"]/Z
    S0 = m["S"]/Z
    # <b_i - o_i Psi | (H - E - d) (b_j - o_j Psi)>
    K = m["K"]/Z - d*S0 - np.outer(m["a"]/Z - d*o, o) - np.outer(o, m["h"]/Z - d*o)
    return S0 - np.outer(o, o), K


def noise(args):
    out = ResultsFile(NOISE, ["box", "A", "g_0", "g_1", "q", "set", "state", "samples", "form", "rule", "eps"])
    base = base_row(args)
    del base["dt"]
    todo = [(state, name, n) for state in args.states for name in args.sets for n in args.samples if not out.has(base | dict(set=name, state=state, samples=n, form="right", rule=args.rules[-1], eps=AVERAGES[-1]))]
    if not todo:
        return
    case = Case(args.shape, args.A, args.a, args.g, args.q, args.cache)
    space = SymmetricSpace(case.X)
    exact = {eps: averaged_response(case.e, case.w, W, eps) for eps in AVERAGES}
    for state in args.states:
        if not any(x[0] == state for x in todo):
            continue
        s = case.state(state)
        ops = operators(max((x[1] for x in todo), key=SETS.index), case.box.x)
        V, place = OperatorVectors(space, s["psi"], ops), {o: i for i, o in enumerate(ops)}
        images = np.zeros((space.dim, len(ops)))
        m = V.matrices(images=images)
        for name in args.sets:
            sub = operators(name, case.box.x)
            use = np.array([place[o] for o in sub])
            theta = np.zeros(len(sub), complex)
            theta[:case.box.N**2] = case.theta.ravel()
            S, K = generators(m, use)
            y = ProjectedProbe(S, K["hamiltonian"], args.cut).response(theta)
            clean = {eps: spectral(*y, eps) for eps in AVERAGES}
            total = np.concatenate([(V.block(r, use)**2).sum(axis=1) for r in V.rows()])
            guide = V.psi**2/2 + total/total.sum()/2
            for n in args.samples:
                if (state, name, n) not in todo:
                    continue
                start, found = time.time(), {}
                for seed in range(args.seeds):
                    rng = np.random.default_rng(1000*seed + 7)
                    parts = [sampled_matrices(V, images, rng.multinomial(n//10, guide/guide.sum())/guide, use) for _ in range(10)]
                    S, K = centered({k: sum(p[k] for p in parts) for k in parts[0]})
                    scale = 1/np.sqrt(np.maximum(np.diag(S), 1e-300))
                    single = [centered(p)[0] for p in parts]
                    v, U = np.linalg.eigh(scale[:, None]*S*scale)
                    spread = np.array([np.einsum("ij,ij->j", U, (scale[:, None]*x*scale) @ U) for x in single]).std(axis=0, ddof=1)/np.sqrt(10)
                    for rule in args.rules:
                        kind, x = rule.split(":")
                        keep = v > (float(x)*v[-1] if kind == "fixed" else np.maximum(float(x)*spread, CUT*v[-1]))
                        X = scale[:, None]*U[:, keep]/np.sqrt(v[keep])
                        for form in ("symmetric", "right"):
                            P = ProjectedProbe.__new__(ProjectedProbe)
                            P.S, P.K, P.x, P.M, P._levels, P.hermitian = S, K, X, X.T @ ((K + K.T)/2 if form == "symmetric" else K) @ X, None, form == "symmetric"
                            t = args.dt*np.arange(round(args.t_max/args.dt) + 1)
                            if P.hermitian:
                                r = {eps: spectral(*P.response(theta), eps) for eps in AVERAGES}
                            else:
                                e, w = P.response(theta)
                                C = np.exp(-1j*np.outer(t, e)) @ w
                                r = {eps: transform(t, C, eps)[:, -1] for eps in AVERAGES}
                            found.setdefault((rule, form), []).append([[np.abs(r[eps] - exact[eps]).max()/exact[eps].max(), np.abs(r[eps] - clean[eps]).max()/exact[eps].max()] for eps in AVERAGES] + [[keep.sum(), P.growth()]])
                for (rule, form), x in found.items():
                    x = np.array(x)
                    for i, eps in enumerate(AVERAGES):
                        row = base | dict(set=name, state=state, samples=n, form=form, rule=rule, eps=eps, seeds=args.seeds, error_mean=f"{x[:, i, 0].mean():.4f}", error_max=f"{x[:, i, 0].max():.4f}", noise_mean=f"{x[:, i, 1].mean():.4f}",
                                          noise_max=f"{x[:, i, 1].max():.4f}", error_exact=f"{np.abs(clean[eps] - exact[eps]).max()/exact[eps].max():.4f}", kept=round(float(x[:, -1, 0].mean()), 1), growth=round(float(x[:, -1, 1].max()), 2), coefficients=len(sub),
                                          seconds=round(time.time() - start, 1))
                        if not out.has(row):
                            out.append(row)
                        if eps == 10 and form == "symmetric":
                            print(*(f"{k}={row[k]}" for k in ("set", "state", "samples", "rule", "error_mean", "error_max", "noise_mean", "error_exact", "kept")), flush=True)


def helium(args):
    from measure_response import nucleus
    from rlm3d.alpha_cubic import jastrow_state
    from rlm3d.projected_alpha import MomentumVectors, symmetric_states
    out = ResultsFile(HELIUM, ["a", "L", "q", "dt", "set", "generator", "state", "eps"])
    base = dict(a=args.a, L=args.L, q="".join(map(str, args.q)), dt=args.dt)
    if not args.limit and all(out.has(base | dict(set=n, generator=g, state=s, eps=AVERAGES[-1])) for n in args.sets for g in args.generators for s in args.states):
        return
    X, E, f, e, w = nucleus(args)
    if args.limit:
        E_state, psi, _, _ = jastrow_state(X)
        y, v = X.response(psi, args.q)
        for r in limit_rows(e, w, y - E_state, v):
            row = base | dict(set="all", generator="hamiltonian", state="product") | {k: r[k] for k in ["eps", *ORDER]} | dict(E=round(E, 3), E_state=round(E_state, 3), overlap=round(float(np.sum(f*psi)), 4), growth=0.0, largest="", coefficients="",
                                                                                                          independent="", states=symmetric_states(args.L, args.q), cut="", gap="", step="", seconds="")
            if not out.has(row):
                out.append(row)
                report(row, "strength", "error")
        return
    t = args.dt*np.arange(round(args.t_max/args.dt) + 1)
    for state in args.states:
        begin, E_state, psi = time.time(), E, f
        if state == "product":
            E_state, psi, _, _ = jastrow_state(X)
        V = m = P = None                                                    # the arrays of the previous state are removed first
        V = MomentumVectors(X, psi, args.q, max(args.sets, key=SETS.index))
        m = V.matrices("commutator" in args.generators)
        build, first = time.time() - begin, {g: {} for g in args.generators}
        print(f"{state}: E = {E_state:.3f} MeV, {len(V.ops)} operators, asymmetry of K {m['asymmetry']:.1e}, {build:.0f} s", flush=True)
        for name in sorted({"P1", *args.sets}, key=SETS.index):
            use = V.subset(name)
            for g in args.generators:
                P = ProjectedProbe(m["S"][np.ix_(use, use)], m[g][np.ix_(use, use)], args.cut)
                theta = np.zeros(len(use), complex)
                theta[0] = 1
                thetas = np.array(list(P.evolve(theta, args.dt, len(t) - 1)))
                file = HELIUM.with_name(f"{HELIUM.stem}_a{args.a:g}_L{args.L}_q{base['q']}_{name}_{state}.npz")
                if g == "hamiltonian" and not file.exists():
                    save_new(file, t=t, correlator=P.correlator(thetas, theta), energies=e, weights=w)
                residual = (t[::4], V.residual(P, thetas[::4], use)) if g == "hamiltonian" else None
                for r in record(e, w, P, theta, t, thetas, residual, first[g]):
                    row = base | dict(set=name, generator=g, state=state) | {k: r.get(k, "") for k in ["eps", *ORDER]} | dict(
                        E=round(E, 3), E_state=round(E_state, 3), overlap=round(float(np.sum(f*psi)), 4), growth=round(P.growth(), 3), largest=round(float(np.abs(P.levels[0]).max()), 1), coefficients=len(use), independent=P.rank,
                        states=V.dim, cut=args.cut, gap=f"{P.gap[0]:.1e} {P.gap[1]:.1e}", step=step_time(P, theta), seconds=round(build, 1))
                    if name in args.sets and not out.has(row):
                        out.append(row)
                        report(row, "independent", "growth", *ORDER[2:])


CASES = [("2x2x2", "4"), ("3x2x2", "4"), ("2x2x2", "8"), ("3x2x2", "8"), ("2x2x2", "12"), ("2x2x2", "16")]


def criteria(args):
    """The errors at the last time in percent for the exact state and the generator hamiltonian, and the criteria of TRUNCATION_PLAN.md and CLOSURE_PLAN.md that follow from the files, in the form of measure_truncation.py criteria.

    reduces    number of the cases with 8 to 16 nucleons with an error below that of 2:pairs, and whether the error for 4 nucleons is not larger by more than 1 percent
    state      criterion 3, error for (16, 8) with the approximate state, and its ratio to that with the exact state
    A          criterion 4, whether the error does not increase from 8 to 12 to 16 nucleons on 8 sites
    time       criterion 5, largest ratio of the error to the smallest error for all times, and whether there are growing modes
    noise      criterion 6, ratio of the mean error with 1e5 samples to that without noise for (16, 8) with the approximate state, for each rule of the cutoff
    """
    read = lambda f: list(csv.DictReader(open(f, newline=""))) if f.exists() else []
    old = {(r["box"], r["A"]): float(r["error"]) for r in read(ROOT/"data/explore_truncation.csv") if r["technique"] == "2:pairs" and r["state"] == "exact" and r["g_0"] == "20.0" and r["eps"] == str(args.eps)}
    rows = {(r["set"], r["generator"], r["state"], r["box"], r["A"]): r for r in read(FILE) if r["eps"] == str(args.eps) and r["g_0"] == "20.0"}
    print("2:pairs", *(f"{100*old[c]:.1f}" for c in CASES), sep=" | ")
    for name in SETS:
        get = lambda c, state="exact", key="error": float(rows[name, "hamiltonian", state, *c][key]) if (name, "hamiltonian", state, *c) in rows else np.nan
        e = [get(c) for c in CASES]
        large = [i for i in range(2, 6) if np.isfinite(e[i])]
        out = [f"{100*x:.1f}" for x in e]
        out.append(f"{sum(e[i] < old[CASES[i]] for i in large)} of {len(large)}, {all(e[i] <= old[CASES[i]] + 0.01 for i in range(2))}")
        out.append(f"{100*get(CASES[5], 'correlated'):.1f} ({get(CASES[5], 'correlated')/e[5]:.2f})")
        out.append("no" if e[2] < e[4] < e[5] else "yes" if np.isfinite(e[4] + e[5]) else "-")
        out.append(f"{np.nanmax([get(c)/max(get(c, key='error_best'), 1e-4) for c in CASES]):.2f}")
        noise = [r for r in read(NOISE) if r["set"] == name and r["eps"] == str(args.eps) and (r["box"], r["A"], r["state"], r["samples"], r["form"]) == (*CASES[5], "correlated", "100000", "symmetric")]
        out.append(", ".join(f"{r['rule']}: {float(r['error_mean'])/float(r['error_exact']):.2f}" for r in noise))
        print(name, *out, sep=" | ")


def summary(args):
    for file in (FILE, HELIUM):
        if file.exists():
            with open(file, newline="") as fh:
                rows = list(csv.DictReader(fh))
            keys = ["box", "A", "g_0"] if file == FILE else ["q"]
            table = {}
            for r in rows:
                table.setdefault((*(r[k] for k in keys), r["state"], r["set"], r["generator"], r["independent"], r["states"], r["growth"]), []).append(f"{show(100*float(r['error']))} ({100*float(r['change'] or 'nan'):.1f}, {100*float(r['estimate'] or 'nan'):.0f})")
            print(*keys, "state set generator independent states growth: error (change, estimate) in percent at 5, 10, and 20 MeV")
            for k, v in table.items():
                print(*k, ":", ", ".join(v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("run", "limit", "spectators", "metric", "rank3", "noise"):
        p = sub.add_parser(name)
        p.add_argument("shape", type=int, nargs=3)
        p.add_argument("A", type=int)
        p.add_argument("--a", type=float, default=2.0)
        p.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
        p.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
        p.add_argument("--cache")
        p.add_argument("--states", nargs="+", default=["exact"])
    p.add_argument("--samples", type=int, nargs="+", default=[1000, 10000, 100000, 1000000])
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--rules", nargs="+", default=["fixed:1e-2", "fixed:1e-3", "fixed:1e-4", "fixed:1e-5", "fixed:1e-6", "noise:3", "noise:10"])
    p = sub.choices["run"]
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--no-residual", action="store_true")
    sub.choices["spectators"].add_argument("--orders", type=int, nargs="+", default=[1, 2], choices=(1, 2))
    sub.choices["rank3"].add_argument("--forms", nargs="+", default=["3:field", "3:pairs"], choices=("3:field", "3:pairs"))
    p = sub.add_parser("helium")
    p.add_argument("a", type=float)
    p.add_argument("L", type=int)
    p.add_argument("--q", type=int, nargs=3, default=[0, 0, 1])
    p.add_argument("--states", nargs="+", default=["exact", "product"])
    p.add_argument("--generators", nargs="+", default=list(GENERATORS))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", action="store_true")
    for name in ("run", "limit", "spectators", "metric", "rank3", "noise", "helium"):
        p = sub.choices[name]
        p.add_argument("--sets", nargs="+", default=["P1"], choices=SETS)
        p.add_argument("--dt", type=float, default=0.005)
        p.add_argument("--t-max", type=float, default=1.5)
        p.add_argument("--cut", type=float, default=CUT)
    sub.add_parser("criteria").add_argument("--eps", type=int, default=10)
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(run=run, limit=limit, spectators=spectators, metric=metric, rank3=rank3, noise=noise, helium=helium, criteria=criteria, summary=summary)[args.part](args)
