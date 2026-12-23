"""The propagation of the triton against the exact reference in the same basis (Stage 11).

    python scripts/measure_triton.py engine A_FM N_R L_MAX [--form exact|terms] [--dt DT ...] [--delta D ...] [--t-max T ...]
    python scripts/measure_triton.py majorana N_R [--dt DT ...] [--delta D ...] [--t-max T]

The angular momenta are restricted to l <= min(L_MAX, 2 r) with r in fm. The profile D(r_n) is that of free_profile for l <= 2 r, and it is multiplied
by one number such that the lowest level in the basis with L_MAX is at -8.482 MeV. These sizes test the propagation and not the physical result.

engine    fast engine. The correlator of three nucleons at one point is compared with the exact one, and the energy of the triton is obtained
          from the correlator with levels() of triton_propagation.py. Rows are appended to data/stage11_engine.csv. The row with
          dt = "extrapolated" contains the extrapolation of the energy in dt^2 from the two smallest time steps.
majorana  Majorana monomials with the dictionary engine for l_max = 0 with the couplings of the settings below. The error is that relative to
          the exact Trotter evolution. Rows are appended to data/stage11_majorana.csv.

err_max      largest error of the correlator, which is 1 at t = 0, up to the time T
energy       energy of the triton without 3 omega/2 from the correlator up to the time T in MeV
energy_exact the same with the exact correlator at the same times, and level is the exact level
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, Params  # noqa: E402
from rlm3d.exact3b import ThreeNucleons  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_coupling import allowed, free_profile, pair_couplings  # noqa: E402
from rlm3d.prop_dict import compile_step, propagate as propagate_majorana  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.three_body_continuum import E_TRITON  # noqa: E402
from rlm3d.triton_propagation import TritonPropagation, exact_correlator, levels, three_body_terms  # noqa: E402
from rlm3d.trotter import Step, make_factor, two_body_groups  # noqa: E402
from rlm3d.tuning import E_DEUTERON, E_TUNE, SCATTERING_LENGTH, target_inverse  # noqa: E402

SAMPLES = 0.004     # MeV^-1, the times of the correlator that are used for the energy


def tuned(a, n_r, l_max, omega):
    """The parameters, the couplings, the scaled profile, the reference, and the propagation."""
    p = Params(a=a, n_r=n_r, l_max=l_max, omega=omega, c_s=0, c_t=0, n_nucleons=3)
    cutoff = 2.0
    c = (pair_couplings(p, E_DEUTERON, cutoff=cutoff),
         pair_couplings(p, E_TUNE, target_inverse(E_TUNE, SCATTERING_LENGTH["1S0"], p.m_n), cutoff=cutoff))
    T = ThreeNucleons(p, "doublet", allowed=allowed(p, cutoff))
    T.set_contact(c)
    D = free_profile(p, cutoff, E_TRITON)
    scale, _ = T.scale_profile(D, E_TRITON)
    T.set_three_body(scale*D)
    return p, T, TritonPropagation(p, c, scale*D, allowed(p, cutoff)), scale


def source(p, T):
    b2 = HBARC**2/(3*p.m_n*p.omega)
    return T.point_state(np.exp(-T.r**2/(2*b2))/T.r)


def lowest(c, shift):
    e, w = levels(c, SAMPLES)
    return e[w > 1e-3][0] - shift


def engine(args):
    base = dict(a=args.a, n_r=args.n_r, l_max=args.l_max, omega=args.omega, form=args.form)
    out = ResultsFile(ROOT/"data/stage11_engine.csv", [*base, "T", "dt", "delta"])
    runs = [(dt, 0.0) for dt in args.dt] + [(args.dt[0], d) for d in args.delta if d > 0]
    runs = [x for x in runs if not all(out.has(base | dict(T=t, dt=x[0], delta=x[1])) for t in args.t_max)]
    if not runs:
        return
    start = time.time()
    p, T, P, scale = tuned(args.a, args.n_r, args.l_max, args.omega)
    t_max = max(args.t_max)
    exact, E, W = exact_correlator(T, source(p, T), SAMPLES*np.arange(round(t_max/SAMPLES) + 1))
    shift, v, build = 1.5*p.omega, P.source(), time.time() - start
    found = {}
    for dt, delta in runs:
        every = round(SAMPLES/dt)
        if abs(every*dt - SAMPLES) > 1e-12:
            raise ValueError("dt has to divide the distance of the samples")
        begin = time.time()
        step = P.compile(dt, args.form)
        c, rec = P.propagate(step, v, round(t_max/dt), delta)
        c, (rot, products) = c[::every], P.rotations(step)
        for t in args.t_max:
            n = round(t/SAMPLES) + 1
            e = lowest(c[:n], shift)
            found[t, dt, delta] = e
            row = base | dict(T=t, dt=dt, delta=delta, states=P.basis.dim, rotations=rot, products=products, scale=round(scale, 4),
                              level=round(E[0] - shift, 5), weight=round(W[0], 4), energy_exact=round(lowest(exact[:n], shift), 5),
                              energy=round(e, 5), err_max=f"{np.abs(c[:n] - exact[:n]).max():.2e}", kept=round(rec.final_rows/P.basis.dim, 3),
                              weight_delta=f"{rec.weight_delta:.1e}", build_time=round(build, 1), run_time=round(time.time() - begin, 1))
            if not out.has(row):
                out.append(row)
            print(*row.values(), flush=True)
    two = sorted(x for x, d in runs if d == 0)[:2]
    for t in args.t_max if len(two) == 2 else ():
        q = (two[1]/two[0])**2
        e = (q*found[t, two[0], 0.0] - found[t, two[1], 0.0])/(q - 1)
        row = base | dict(T=t, dt="extrapolated", delta=0.0, states=P.basis.dim, level=round(E[0] - shift, 5), energy=round(e, 5))
        if not out.has(row):
            out.append(row)
        print(*row.values(), flush=True)


def majorana(args):
    out = ResultsFile(ROOT/"data/stage11_majorana.csv", ["n_r", "dt", "T", "delta"])
    p = Params(a=2.0, n_r=args.n_r, l_max=0, omega=4.0, c_s=0, c_t=0, n_nucleons=3)
    c = np.full((1, p.n_r), -900.0), np.full((1, p.n_r), -600.0)
    P = TritonPropagation(p, c, np.full(p.n_r, 3000.0))
    v = P.source()
    O = {tuple(s): x for s, x in zip(P.basis.states.tolist(), v) if x}
    h, d3 = [[t] for t in P.one_body] + two_body_groups(P.two_body), three_body_terms(p, P.d_3)
    for dt in args.dt:
        steps = round(args.t_max[0]/dt)
        order = [(f, dt/2) for f in h] + [(d3, dt)] + [(f, dt/2) for f in h[::-1]]
        compiled = compile_step(Step([(make_factor(f), tau) for f, tau in order]))
        ref, _ = P.propagate(P.compile(dt), v, steps)
        for delta in args.delta:
            item = dict(n_r=args.n_r, dt=dt, T=args.t_max[0], delta=delta)
            if out.has(item):
                continue
            stop = ""
            try:
                got, rec = propagate_majorana(compiled, O, p.n_modes, steps, delta=delta, cut="rotation", max_rows=2_000_000,
                                              max_seconds=args.seconds)
            except PropagationStopped as e:
                got, rec, stop = e.out, e.record, type(e).__name__
            err = np.abs(got[:, 0] - ref[:len(got)])
            row = item | dict(n_modes=p.n_modes, states=P.basis.dim, generators=sum(len(f) for f in compiled), rows=rec.final_rows,
                              peak_rows=rec.peak_rows, steps=len(got) - 1, err_max=f"{err.max():.2e}", weight_delta=f"{rec.weight_delta:.2e}",
                              stopped=stop, run_time=round(rec.wall_time, 1))
            out.append(row)
            print(*row.values(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["engine", "majorana"])
    ap.add_argument("size", type=float, nargs="+")
    ap.add_argument("--form", choices=["exact", "terms"], default="exact")
    ap.add_argument("--dt", type=float, nargs="+", default=[0.002, 0.001])
    ap.add_argument("--delta", type=float, nargs="+", default=[0.0])
    ap.add_argument("--t-max", type=float, nargs="+", default=[1.0])
    ap.add_argument("--omega", type=float, default=4.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()
    if args.part == "engine":
        args.a, args.n_r, args.l_max = args.size[0], int(args.size[1]), int(args.size[2])
        engine(args)
    else:
        args.n_r = int(args.size[0])
        majorana(args)
