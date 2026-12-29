"""Inelastic scattering of two deuterons on the cubic lattice from operator propagation (DD_SCATTERING_PLAN.md).

    python scripts/measure_dd_inelastic.py tune A_FM L
    python scripts/measure_dd_inelastic.py exact A_FM L S [--shells N] [--t-max T] [--single]
    python scripts/measure_dd_inelastic.py window A_FM L S
    python scripts/measure_dd_inelastic.py truncate A_FM L S --source SOURCE [--truncations NAME ...] [--dt DT] [--t-max T] [--delta DELTA] [--seconds S]
    python scripts/measure_dd_inelastic.py amplitudes A_FM L S
    python scripts/measure_dd_inelastic.py summary

tune        fits D to the triton and appends to data/explore_dd_inelastic_couplings.csv
exact       saves the exact correlators of all channels and shells in data/explore_dd_inelastic_exact_S<S>_a<a>_L<L>.npz
window      applies both estimators to the exact correlators that are cut at T = 0.2, 0.4, 1 MeV^-1 and at the end, and appends to data/explore_dd_inelastic_window.csv
truncate    saves the correlators of each truncation in data/explore_dd_inelastic_S<S>_a<a>_L<L>_<truncation>_<source>_dt<dt>_T<T>_del<delta>.npz with : replaced by -, and appends the errors of the correlators to data/explore_dd_inelastic_error.csv
amplitudes  applies both estimators to all files of truncate and appends to data/explore_dd_inelastic_amplitudes.csv
summary     prints the errors of the inelastic amplitudes of all truncations
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.dd_channels import breakup_energies, channel_state, cube, local_state, momentum_orbits, scattering_params, shells, triton_state  # noqa: E402
from rlm3d.dd_cubic import deuteron_energy  # noqa: E402
from rlm3d.dd_exact import FourNucleons, Overlaps  # noqa: E402
from rlm3d.dd_truncated import SOURCES, TRUNCATIONS, parse  # noqa: E402
from rlm3d.dd_window import load_exact, packet_rows, resos_rows, state_list  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402

DATA = ROOT/"data"
WINDOW_COLUMNS = ("a", "L", "S", "source", "estimator", "E", "eps", "T", "packet", "degree", "S11", "S12", "S21", "S22", "P_elastic", "P_sum", "P_transfer", "defect", "top", "E_top", "T_top",
                  "final", "initial", "status", "window", "r_0", "width", "k", "r_0f", "width_f", "k_f", "S_packet", "S_free", "S_div", "early", "P_f", "omitted", "image")


def number(x):
    """Six digits for the table, and complex numbers in the form of Python."""
    if isinstance(x, (complex, np.complexfloating)):
        return f"{x.real:.6g}{x.imag:+.6g}j"
    return f"{x:.6g}" if isinstance(x, (float, np.floating)) else x


def exact_name(a, L, S):
    return DATA/f"explore_dd_inelastic_exact_S{S}_a{a:g}_L{L}.npz"


def tune(a, L):
    """The couplings and the energies and kinetic masses of the clusters."""
    out = ResultsFile(DATA/"explore_dd_inelastic_couplings.csv", ("a", "L"))
    if out.has(dict(a=a, L=L)):
        return
    p, q = scattering_params(a, L, 2), scattering_params(a, L, 0)
    from rlm3d.basis import HBARC
    step = triton_state(q, (0, 0, 1))[0] - triton_state(q)[0]
    row = dict(a=a, L=L, c_s=p.c_s, c_t=p.c_t, D=q.d_3, D_site=q.d_3/a**6, E_d=deuteron_energy(p), E_t0=triton_state(p)[0], E_t=triton_state(q)[0],
               mass_t=HBARC**2*(2*np.pi/(a*L))**2/(2*step)/(3*p.m_n), release=-shells(q, "tp")[0].energy)
    print(row, flush=True)
    out.append(row)


def exact(a, L, S, count, t_max, single):
    """The recursions of the initial states. For L <= 4 the local pairs are also used as initial states."""
    path = exact_name(a, L, S)
    if path.exists():
        print(path.name, "exists")
        return
    start, p = time.time(), scattering_params(a, L, S)
    X = FourNucleons(p, S, workers=4, dtype=np.float32 if single else float)
    channels = ("dd",) if S == 2 else ("dd0", "tp")
    initial = [x for c in channels for x in state_list(p, c)[:count]]
    state = lambda c, key: channel_state(p, c, next(x for x in shells(p, c) if str(x.q) == key))
    out, tol = {}, 1e-5 if single else 1e-8
    if S == 2:
        keys, energies = breakup_energies(p)
        final, project = state_list(p, "dd") + [("dpn", f"{P}:{i}", 0, E) for (P, i), E in zip(keys, energies)], Overlaps(p)
    else:
        final = initial
        project = [state(c, k).astype(X.dtype) for c, k, *_ in final]
    lists = dict(final=final, initial=initial)
    jobs = [("initial", n, None) for n in range(len(initial))]
    if L <= 4:
        images = cube(L)
        R = [q for q, _ in momentum_orbits(L) if S == 0 or any(q)]
        lists["local"] = [("local", str(q), 1, 0.0) for q in R]
        jobs += [("local", n, q) for n, q in enumerate(R)]
    for kind, n, q in jobs:
        if kind == "local":
            v = local_state(p, S, q)
            v = sum(v[:, g][:, :, g][:, :, :, g] for g in images)/len(images)       # the final states have the symmetry of the cube
        else:
            v = project[n] if S == 0 else state(*initial[n][:2])
        r = X.recursion(v, project, t_max=t_max, tol=tol)
        for name in ("norm", "alpha", "beta"):
            out[f"{kind}{n}_{name}"] = getattr(r, name)
        out[f"{kind}{n}_overlaps"] = r.overlaps.astype(np.float32 if L > 4 else float)
        print(f"{kind} {n} steps {len(r.alpha)} seconds {time.time() - start:.1f}", flush=True)
    for k, x in lists.items():
        out |= {k + "_channel": [y[0] for y in x], k + "_key": [y[1] for y in x], k + "_n": [y[2] for y in x], k + "_energy": [y[3] for y in x]}
    save_new(path, a=a, L=L, S=S, c_s=p.c_s, c_t=p.c_t, d_3=p.d_3, threshold=2*deuteron_energy(p), t_max=t_max, single=single, tol=tol, seconds=time.time() - start, **out)


def write_rows(out, rows, **common):
    for row in rows:
        if "S" in row:
            row["S_packet"] = row.pop("S")
        row = {**common, **row}
        row["packet"] = f"{row['final']}<-{row['initial']}" if row["estimator"] == "packet" else ""
        row = {k: number(row.get(k, "")) for k in out.columns}
        if not out.has(row):
            out.append(row)


def window(a, L, S):
    out = ResultsFile(DATA/"explore_dd_inelastic_window.csv", ("a", "L", "S", "source", "estimator", "E", "eps", "T", "packet", "degree"))
    out.columns = WINDOW_COLUMNS
    p, source = scattering_params(a, L, S), load_exact(exact_name(a, L, S))[0]
    t_end = float(np.load(exact_name(a, L, S))["t_max"])
    write_rows(out, resos_rows(p, S, source), a=a, L=L, S=S, source="deuteron", estimator="resos")
    write_rows(out, packet_rows(p, S, source, t_end=t_end), a=a, L=L, S=S, source="deuteron", estimator="packet")


STAGES = dict(tune="Stage 3", exact="Stages 1 and 3", window="Stages 1 and 3", truncate="Stages 2 and 4", amplitudes="Stages 2 and 4", summary="Stage 5")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in STAGES:
        s = sub.add_parser(name)
        if name == "summary":
            continue
        s.add_argument("a", type=float)
        s.add_argument("L", type=int)
        if name != "tune":
            s.add_argument("S", type=int, choices=[0, 2])
        if name == "exact":
            s.add_argument("--shells", type=int, default=None, help="number of initial shells of each channel, and for S = 0 also of the final ones")
            s.add_argument("--t-max", type=float, default=6.0, help="time in MeV^-1 up to which the recursion is converged")
            s.add_argument("--single", action="store_true", help="use single precision")
        if name == "truncate":
            s.add_argument("--source", choices=SOURCES, required=True)
            s.add_argument("--truncations", nargs="+", default=list(TRUNCATIONS), help="names of rlm3d/dd_truncated.py")
            s.add_argument("--dt", type=float, default=0.01)
            s.add_argument("--t-max", type=float, default=1.0)
            s.add_argument("--delta", type=float, default=1e-5)
            s.add_argument("--seconds", type=float, default=1200.0, help="limit for one truncation, after which the correlators are saved up to the last complete step")
    args = ap.parse_args()
    if args.part == "truncate":
        for name in args.truncations:
            parse(name)
    if args.part == "tune":
        tune(args.a, args.L)
        sys.exit()
    if args.part == "exact":
        exact(args.a, args.L, args.S, args.shells, args.t_max, args.single)
        sys.exit()
    if args.part == "window":
        window(args.a, args.L, args.S)
        sys.exit()
    sys.exit(f"the part {args.part} is not written, see {STAGES[args.part]} of DD_SCATTERING_PLAN.md")
