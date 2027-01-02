"""Inelastic scattering of two deuterons on the cubic lattice from operator propagation (DD_SCATTERING_PLAN.md).

    python scripts/measure_dd_inelastic.py tune A_FM L
    python scripts/measure_dd_inelastic.py exact A_FM L S [--shells N] [--t-max T] [--single]
    python scripts/measure_dd_inelastic.py window A_FM L S
    python scripts/measure_dd_inelastic.py truncate A_FM L S --source SOURCE [--truncations NAME ...] [--dt DT] [--t-max T] [--delta DELTA] [--seconds S] [--memory GB] [--every N]
    python scripts/measure_dd_inelastic.py amplitudes A_FM L S
    python scripts/measure_dd_inelastic.py summary
    python scripts/measure_dd_inelastic.py comparison
    python scripts/measure_dd_inelastic.py conclusion

tune        fits D to the triton and appends to data/explore_dd_inelastic_couplings.csv
exact       saves the exact correlators of all channels and shells in data/explore_dd_inelastic_exact_S<S>_a<a>_L<L>.npz, or with --shells N in the file with the ending _nN, and the other parts use the file with the largest N
window      applies both estimators to the exact correlators that are cut at T = 0.2, 0.4, 1 MeV^-1 and at the end, and appends to data/explore_dd_inelastic_window.csv
truncate    saves the correlators of each truncation in data/explore_dd_inelastic_S<S>_a<a>_L<L>_<truncation>_<source>_dt<dt>_T<T>_del<delta>.npz with : replaced by -, and appends the errors of the correlators to data/explore_dd_inelastic_error.csv
amplitudes  applies both estimators to all files of truncate and appends to data/explore_dd_inelastic_amplitudes.csv
summary     prints the smallest epsilon and the largest time for which the inelastic probability has an error below 20 percent, and appends them to data/explore_dd_inelastic_summary.csv
comparison  saves the errors of the correlators and of the inelastic probability of every truncation in one table (data/explore_dd_inelastic_comparison.csv) and does not overwrite an existing file
conclusion  saves the largest time up to which the inelastic probability has an error below 20 percent for all energies in data/explore_dd_inelastic_conclusion.csv, after the part comparison
"""
import argparse
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # The module does not exist on Windows, where the limit of the memory is not applied.
    resource = None

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.dd_channels import breakup_energies, breakup_states, channel_state, cube, density_of_states, deuteron_wave, local_state, momentum_orbits, scattering_params, shells, triton_state  # noqa: E402
from rlm3d.dd_cubic import deuteron_energy  # noqa: E402
from rlm3d.dd_exact import FourNucleons, Overlaps  # noqa: E402
from rlm3d.dd_amplitudes import integration_weights  # noqa: E402
from rlm3d.dd_truncated import HALF, SOURCES, TRUNCATIONS, correlators, parse, shell_function  # noqa: E402
from rlm3d.dd_window import ENERGIES, Sampled, load_exact, packet_rows, resos_rows, state_list  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402

DATA = ROOT/"data"
WINDOW_COLUMNS = ("a", "L", "S", "source", "estimator", "E", "eps", "T", "packet", "degree", "S11", "S12", "S21", "S22", "P_elastic", "P_sum", "P_transfer", "defect", "top", "E_top", "T_top",
                  "final", "initial", "status", "window", "r_0", "width", "k", "r_0f", "width_f", "k_f", "S_packet", "S_free", "S_div", "early", "P_f", "omitted", "image")


def number(x):
    """Six digits for the table, and complex numbers in the form of Python."""
    if isinstance(x, (complex, np.complexfloating)):
        return f"{x.real:.6g}{x.imag:+.6g}j"
    return f"{x:.6g}" if isinstance(x, (float, np.floating)) else x


def exact_name(a, L, S, count=None):
    """The file of the exact correlators. With count it is the one with this number of shells of each channel, and without it the one with the largest number of shells that exists.

    The files without a number in the name were computed first. For L = 6 most of them contain only 6 or 10 shells, which omit a part of the packets."""
    name = f"explore_dd_inelastic_exact_S{S}_a{a:g}_L{L}"
    if count is not None:
        return DATA/f"{name}_n{count}.npz"
    more = sorted(DATA.glob(f"{name}_n*.npz"), key=lambda x: int(x.stem.split("_n")[-1]))
    return more[-1] if more else DATA/f"{name}.npz"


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
    path = exact_name(a, L, S, count)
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
        out[f"{kind}{n}_overlaps"] = r.overlaps.astype(np.float32)
        print(f"{kind} {n} steps {len(r.alpha)} seconds {time.time() - start:.1f}", flush=True)
    for k, x in lists.items():
        out |= {k + "_channel": [y[0] for y in x], k + "_key": [y[1] for y in x], k + "_n": [y[2] for y in x], k + "_energy": [y[3] for y in x]}
    save_new(path, a=a, L=L, S=S, c_s=p.c_s, c_t=p.c_t, d_3=p.d_3, threshold=2*deuteron_energy(p), t_max=t_max, single=single, tol=tol, seconds=time.time() - start, **out)


def file_name(a, L, S, name, source, dt, t_max, delta):
    return DATA/f"explore_dd_inelastic_S{S}_a{a:g}_L{L}_{name.replace(':', '-')}_{source}_dt{dt:g}_T{t_max:g}_del{delta:g}.npz"


def final_states(p, S, final):
    """The states of the list in the file of the part exact."""
    out, table = [], {}
    for channel, key, *_ in final:
        if channel == "dpn":
            P, i = key.split(":")
            out.append(channel_state(p, "dpn", (tuple(int(x) for x in P.strip("()").split(",")), int(i))))
        else:
            table.setdefault(channel, {str(x.q): x for x in shells(p, channel)})
            out.append(channel_state(p, channel, table[channel][key]))
    return out


def truncate(a, L, S, source, names, dt, t_max, delta, seconds, every):
    """The correlators of all truncations. The name circuit is the exact evolution with the same Trotter circuit, for L <= 3."""
    p, exact_file = scattering_params(a, L, S), exact_name(a, L, S)
    deuteron, local = load_exact(exact_file)
    ref = deuteron if source == "deuteron" else local
    everything, final = None, ref.final
    n_steps = int(round(t_max/dt))
    for name in names:
        path = file_name(a, L, S, name, source, dt, t_max, delta)
        if path.exists():
            continue
        t = None if name == "circuit" else parse(name)
        everything = everything or final_states(p, S, final)
        channel = {2: "dd", 0: "dd0"}[S]
        initial = [x[1] for x in ref.initial if source == "local" or x[0] == channel]
        if source == "local":
            start = [tuple(int(x) for x in q.strip("()").split(",")) for q in initial]
        else:
            start = [next(x for x in shells(p, channel) if str(x.q) == q) for q in initial]
        # the pair operators with +half are available for the final states of two deuterons only
        use = [i for i, x in enumerate(final) if not (t and t.half and t.engine == "pair") or x[0] == channel]
        stopped = ""
        try:
            if t is None:
                begin, X = time.time(), FourNucleons(p, S)
                states = [local_state(p, S, R) for R in start] if source == "local" else [channel_state(p, channel, x) for x in start]
                C, record = X.correlators(everything, states, dt*every*np.arange(n_steps//every + 1), dt=dt), {}
                record["seconds"] = time.time() - begin
            else:
                C, record = correlators(p, S, name, source, [everything[i] for i in use], start, dt, n_steps, delta, seconds, every)
        except NotImplementedError as error:
            print(name, source, "not available:", error, flush=True)
            continue
        except PropagationStopped as stop:
            C, record, stopped = stop.out, stop.record, str(stop)
        except MemoryError as error:
            C, record, stopped = np.zeros((0, len(use), len(start))), dict(seconds=0.0, steps=-1), f"MemoryError: {error}"
        times = dt*every*np.arange(len(C))
        C = C*np.exp(1j*ref.threshold*times)[:, None, None]
        save_new(path, a=a, L=L, S=S, truncation=name, source=source, dt=dt, delta=delta, times=times, C=C.astype(np.complex64), final=use, initial=initial, stopped=stopped,
                 **{"record_" + k: v for k, v in record.items()})
        print(f"{name} {source} steps {(len(C) - 1)*every} of {n_steps} seconds {record['seconds']:.0f} peak {record.get('peak', 0)} {stopped}", flush=True)
        errors(path)


ERROR_COLUMNS = ("a", "L", "S", "truncation", "source", "dt", "T", "delta", "final", "initial", "t_end", "t10", "err_0.05", "err_0.1", "err_0.2", "err_0.4", "transform_2", "transform_4", "transform_10", "transform_20",
                 "removed", "weight", "peak", "omitted", "seconds", "stopped")


def integral(times, y, z):
    return np.tensordot(np.exp(1j*z*times)*integration_weights(times), y, axes=(0, 0))


def errors(path):
    """The errors relative to the exact correlator in continuous time. t10 is the largest time up to which the error is below 10 percent of the connected correlator at the same time, err_t the relative error at the time t, and
    transform_eps the largest relative error of the transform at E = 0, 2, 5, and 10 MeV. The final states are the three lowest shells of each channel, and for dpn the norm of the vector of all states."""
    d = np.load(path)
    a, L, S, source = float(d["a"]), int(d["L"]), int(d["S"]), str(d["source"])
    out = ResultsFile(DATA/"explore_dd_inelastic_error.csv", ("a", "L", "S", "truncation", "source", "dt", "T", "delta", "final", "initial"))
    pair = load_exact(exact_name(a, L, S))
    ref = pair[0] if source == "deuteron" else pair[1]
    times, C, use = d["times"], d["C"], d["final"]
    if len(times) == 0:
        return
    columns = [next(i for i, x in enumerate(ref.initial) if x[1] == q and (source == "local" or x[0] in ("dd", "dd0"))) for q in d["initial"].tolist()]
    exact_values = ref.values(times)[:, use][:, :, columns]
    final = [ref.final[i] for i in use]
    groups = {}
    for i, x in enumerate(final):
        if x[0] == "dpn":
            groups.setdefault("dpn", []).append(i)
        elif sum(k.startswith(x[0] + " ") for k in groups) < 3:
            groups[f"{x[0]} {x[1]}"] = [i]
    for n, key in enumerate(d["initial"].tolist()[:3]):
        i0 = ref.initial[columns[n]]
        for name, rows in groups.items():
            same = np.array([1.0*(final[r][:2] == i0[:2]) for r in rows])
            connected = exact_values[:, rows, n] - np.exp(-1j*i0[3]*times)[:, None]*same
            error, size = np.linalg.norm(C[:, rows, n] - exact_values[:, rows, n], axis=1), np.linalg.norm(connected, axis=1)
            bad = np.nonzero(error > 0.1*size)[0]
            row = dict(a=a, L=L, S=S, truncation=str(d["truncation"]), source=source, dt=float(d["dt"]), T=path.stem.split("_T")[1].split("_")[0], delta=float(d["delta"]), final=name, initial=key, t_end=times[-1],
                       t10=times[bad[0] - 1] if len(bad) and bad[0] > 0 else 0.0 if len(bad) else times[-1])
            for t in (0.05, 0.1, 0.2, 0.4):
                k = int(np.argmin(np.abs(times - t)))
                row[f"err_{t:g}"] = error[k]/size[k] if abs(times[k] - t) < 1e-6 else ""
            for eps in (2, 4, 10, 20):
                if len(times) > 3:
                    q = [[np.linalg.norm(integral(times, y, E + 1j*eps)) for y in (C[:, rows, n] - exact_values[:, rows, n], connected)] for E in (0, 2, 5, 10)]
                    row[f"transform_{eps}"] = max(x/y for x, y in q)
            row |= {k: d["record_" + k].item() if "record_" + k in d else "" for k in ("removed", "weight", "peak", "omitted", "seconds")} | dict(stopped=str(d["stopped"]))
            row = {k: number(row.get(k, "")) for k in ERROR_COLUMNS}
            if not out.has(row):
                out.append(row)


def write_rows(out, rows, **common):
    for row in rows:
        if "S" in row:
            row["S_packet"] = row.pop("S")
        row = {**common, **row}
        row["packet"] = f"{row['final']}<-{row['initial']}" if row["estimator"] == "packet" else ""
        row = {k: number(row.get(k, "")) for k in out.columns}
        if not out.has(row):
            out.append(row)


AMPLITUDE_COLUMNS = ("a", "L", "S", "truncation", "source", "dt", "T", "delta", "estimator", "E", "eps", "t_max", "packet", "degree", "t_used", "S11", "S11_exact", "S11_zero", "P_elastic", "P_elastic_exact", "P_elastic_zero",
                     "P_sum", "P_sum_exact", "P_sum_zero", "S21", "S21_exact", "S21_zero", "P_transfer", "P_transfer_exact", "P_transfer_zero", "S_packet", "S_packet_exact", "S_free", "P_f", "P_f_exact")


def shells_from_local(p, S, C, initial, final):
    """The correlators with the shells of two deuterons as initial states from those with the local pairs at the distances R. The overlap of the two local pairs with the two deuterons is divided out.

    The local pairs also contain the unbound states of a pair. Their overlap with the states of dpn without an exchange of nucleons is returned with that of the shells, and it is subtracted as the disconnected part. It would otherwise give a
    breakup without an interaction, which is larger than the breakup by a factor of about 40 for L = 4 and a = 4 fm."""
    channel, L = {2: "dd", 0: "dd0"}[S], p.L
    R = [tuple(int(x) for x in q.strip("()").split(",")) for q in initial]
    count = [len(dict(momentum_orbits(L))[q]) for q in R]
    s = shells(p, channel)
    weight = np.array([[n*shell_function(p, x)[p.site(q)]/(deuteron_wave(p, x.q).sum()**2/p.n_sites) for x in s] for q, n in zip(R, count)])
    out = state_list(p, channel)
    same = np.array([[1.0*(x[:2] == i[:2]) for i in out] for x in final])
    for n, x in enumerate(final):
        if x[0] == "dpn":
            P, k = x[1].split(":")
            i = next(i for i, y in enumerate(out) if y[1] == P)
            q = s[i].q
            same[n, i] = np.sqrt(2)*breakup_states(p, q)[1][int(k)].sum()/deuteron_wave(p, q).sum()
    return C @ weight, out, same


def amplitudes(a, L, S):
    """Both estimators for all files of the part truncate, with the exact correlators at the same times for the same source. The energies are those for which the channel of two deuterons is open, and the degrees of the interpolation are 0 and 2."""
    out = ResultsFile(DATA/"explore_dd_inelastic_amplitudes.csv", ("a", "L", "S", "truncation", "source", "dt", "T", "delta", "estimator", "E", "eps", "t_max", "packet", "degree"))
    p, pair = scattering_params(a, L, S), load_exact(exact_name(a, L, S))
    channel = {2: "dd", 0: "dd0"}[S]
    energies = [E for E in ENERGIES if np.isfinite(density_of_states(p, channel, E)[0])]
    for path in sorted(DATA.glob(f"explore_dd_inelastic_S{S}_a{a:g}_L{L}_*.npz")):
        d = np.load(path)
        times, source = d["times"], str(d["source"])
        common = dict(a=a, L=L, S=S, truncation=str(d["truncation"]), source=source, dt=float(d["dt"]), T=path.stem.split("_T")[1].split("_")[0], delta=float(d["delta"]))
        if len(times) < 4 or (*[number(v) if isinstance(v, float) else str(v) for v in common.values()],) in {k[:8] for k in out.done}:
            continue
        ref = pair[0] if source == "deuteron" else pair[1]
        columns = [next(i for i, x in enumerate(ref.initial) if x[1] == q and (source == "local" or x[0] == channel)) for q in d["initial"].tolist()]
        final, both = [ref.final[i] for i in d["final"]], []
        for C in (d["C"].astype(complex), ref.values(times)[:, d["final"]][:, :, columns]):
            if source == "local":
                C, initial, same = shells_from_local(p, S, C, d["initial"].tolist(), final)
            else:
                initial, same = [ref.initial[i] for i in columns], None
            both.append(Sampled(times, C, final, initial, same))
        cuts = [t for t in (0.1, 0.2, 0.4) if t < times[-1] - 1e-9] + [np.inf]
        rows = [resos_rows(p, S, x, cuts, energies, degrees=(0, 2), initial_channels=(channel,)) for x in both]
        # both estimators are computed before the first row is written, since a file with rows in the table is not computed again
        packets = [packet_rows(p, S, x, [t for t in cuts if np.isfinite(t)] + [times[-1]], energies, dt=times[1], t_end=times[-1], initial_channels=(channel,)) for x in both]
        zero = {(r["E"], r["eps"], r["degree"]): r for r in rows[1] if r["T"] == 0}
        for r, x in zip(*rows):
            if r["T"] == 0:
                continue
            row = dict(estimator="resos", E=r["E"], eps=r["eps"], degree=r["degree"], t_max=r["T"], t_used=min(r["T"], times[-1]))
            for k in ("S11", "S21", "P_elastic", "P_sum", "P_transfer"):
                if k in r:
                    row |= {k: r[k], k + "_exact": x[k], k + "_zero": zero[r["E"], r["eps"], r["degree"]][k]}
            append(out, AMPLITUDE_COLUMNS, common | row)
        for r, x in zip(*packets):
            if r["status"]:
                continue
            append(out, AMPLITUDE_COLUMNS, common | dict(estimator="packet", E=r["E"], t_max=r["T"], packet=f"{r['final']}<-{r['initial']}", t_used=r["window"], S_packet=r["S"], S_packet_exact=x["S"], S_free=r["S_free"],
                                                          P_f=r["P_f"], P_f_exact=x["P_f"]))
        print(path.name, flush=True)


def append(out, columns, row):
    row = {k: number(row.get(k, "")) for k in columns}
    if not out.has(row):
        out.append(row)


def smallest_epsilon(rows, passes):
    """The row with the smallest epsilon for which passes holds for this and all larger values of epsilon at the same last time, and among these the one with the largest time. None if there is none."""
    found = []
    for t in {r["t_used"] for r in rows}:
        last = None
        for r in sorted((r for r in rows if r["t_used"] == t), key=lambda r: -float(r["eps"])):
            if not passes(r):
                break
            last = r
        if last is not None:
            found.append(last)
    return min(found, key=lambda r: (float(r["eps"]), -float(r["t_used"])), default=None)


def accurate_until(row, rows, error):
    """True if the error is below 20 percent for this row and for all rows with the same epsilon and a shorter time."""
    return all(error(r) < 0.2 for r in rows if r["eps"] == row["eps"] and float(r["t_used"]) <= float(row["t_used"]))


def summary():
    """For every truncation the smallest epsilon and the largest time for which the inelastic probability has an error below 20 percent, from the table of the part amplitudes.

    The columns eps_min and t_max are this criterion alone. At short times the form zero, which contains no interaction, can also have an error below 20 percent, so that the criterion does not test the truncation. The columns with resolved require in
    addition that the error of the form zero is above 20 percent, and that both conditions hold for all larger values of epsilon at the same time. error_time is the relative change of the exact probability between the time t_resolved and the
    complete time of the part window, which is only known for the source with two deuterons.

    The columns with steady require in addition to those with resolved that the error is below 20 percent at all shorter times in the table with the same epsilon. An error that is small only at the end can be caused by a cancellation."""
    import csv
    with open(DATA/"explore_dd_inelastic_amplitudes.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh)]
    with open(DATA/"explore_dd_inelastic_window.csv", newline="") as fh:
        complete = {(r["S"], float(r["a"]), r["L"], r["degree"], r["E"], r["eps"]): r for r in csv.DictReader(fh) if r["estimator"] == "resos" and r["T"] == "inf"}
    groups = {}
    for r in rows:
        if r["estimator"] == "resos":
            groups.setdefault((r["S"], float(r["a"]), int(r["L"]), r["truncation"], r["source"], r["delta"], r["degree"]), []).append(r)
    columns = ("S", "a", "L", "truncation", "source", "delta", "degree", "E", "quantity", "eps_min", "t_max", "error", "error_zero", "eps_resolved", "t_resolved", "error_resolved", "error_time", "eps_steady", "t_steady", "error_steady", "largest_time")
    out = ResultsFile(DATA/"explore_dd_inelastic_summary.csv", columns[:9])
    out.columns = columns
    for key, items in sorted(groups.items()):
        for E in sorted({r["E"] for r in items}, key=float):
            for quantity in ("P_sum", "P_elastic") if key[0] == "2" else ("P_transfer", "P_elastic"):
                use = [r for r in items if r["E"] == E and r[quantity]]
                error = lambda r, k="": abs(float(r[quantity + k]) - float(r[quantity + "_exact"]))/abs(float(r[quantity + "_exact"]))
                row = dict(zip(columns, key)) | dict(E=E, quantity=quantity, largest_time=max((float(r["t_used"]) for r in use), default=""))
                best = min((r for r in use if error(r) < 0.2), key=lambda r: (float(r["eps"]), -float(r["t_used"])), default=None)
                if best is not None:
                    row |= dict(eps_min=float(best["eps"]), t_max=float(best["t_used"]), error=error(best), error_zero=error(best, "_zero"))
                best = smallest_epsilon(use, lambda r: error(r) < 0.2 <= error(r, "_zero"))
                if best is not None:
                    row |= dict(eps_resolved=float(best["eps"]), t_resolved=float(best["t_used"]), error_resolved=error(best))
                    full = complete.get((key[0], key[1], str(key[2]), key[6], E, best["eps"]))
                    if key[4] == "deuteron" and full is not None and full[quantity]:
                        row["error_time"] = abs(float(best[quantity + "_exact"])/float(full[quantity]) - 1)
                best = smallest_epsilon(use, lambda r: error(r, "_zero") >= 0.2 and accurate_until(r, use, error))
                if best is not None:
                    row |= dict(eps_steady=float(best["eps"]), t_steady=float(best["t_used"]), error_steady=error(best))
                append(out, columns, row)
                print(*[row.get(k, "") if not isinstance(row.get(k), float) else f"{row[k]:.3g}" for k in columns], sep="  ")


def comparison():
    """One row for every truncation, box, and source with the errors of the correlators and of the inelastic probability next to each other, from the tables error and amplitudes.

    The correlators are those from the lowest shell of the source to the inelastic channel (dpn for S = 2 and the lowest shell of tp for S = 0). The error of the probability is the median over the energies for the degree 0, and zero_T_eps is that of
    the form without an interaction. An amplitude can have a small error although its correlators are not accurate, if the errors cancel in the sum over the states and in the integral over the time."""
    import csv
    tables = []
    for name in ("error", "amplitudes"):
        with open(DATA/f"explore_dd_inelastic_{name}.csv", newline="") as fh:
            tables.append(list(csv.DictReader(fh)))
    columns = ("S", "a", "L", "source", "truncation", "delta", "T")
    times, epsilons = ("0.1", "0.2", "0.4", "inf"), ("4", "10")
    inelastic, probabilities = {}, {}
    for r in tables[0]:
        if r["final"].startswith("dpn" if r["S"] == "2" else "tp"):
            inelastic.setdefault(tuple(r[c] for c in columns), r)
    for r in tables[1]:
        quantity = "P_sum" if r["S"] == "2" else "P_transfer"
        if r["estimator"] == "resos" and r["degree"] == "0" and r["eps"] in epsilons and r[quantity]:
            for k in ("", "_zero"):
                probabilities.setdefault((*(r[c] for c in columns), r["t_max"], r["eps"], k), []).append(abs(float(r[quantity + k])/float(r[quantity + "_exact"]) - 1))
    path = DATA/"explore_dd_inelastic_comparison.csv"
    if path.exists():
        print(path.name, "exists")
        return
    out = ResultsFile(path, columns)
    for key, r in sorted(inelastic.items()):
        row = dict(zip(columns, key)) | {k: r[k] for k in ("t_end", "t10", "transform_4", "transform_10")}
        for t in times:
            for e in epsilons:
                for k, name in (("", "error"), ("_zero", "zero")):
                    x = probabilities.get((*key, t, e, k))
                    row[f"{name}_{t}_{e}"] = float(np.median(x)) if x else ""
        out.append(row | dict(omitted=r["omitted"], seconds=r["seconds"], stopped=r["stopped"]))
    print(path.name, len(inelastic), "rows")


def largest_time(items):
    """The largest time up to which all errors are below 20 percent, with the largest error and the median error of the form zero at this time, or None.

    items[t] is a list of pairs with the error of the truncation and that of the form zero, one for each energy. A time is used only if the median error of the form zero is at least 20 percent, since the truncation is not tested otherwise."""
    found = None
    for t in sorted(items):
        errors, zero = np.array(items[t]).T
        if errors.max() >= 0.2:
            break
        if np.median(zero) >= 0.2:
            found = t, float(errors.max()), float(np.median(zero))
    return found


def conclusion():
    """For every truncation, box, source, and epsilon the largest time up to which the inelastic probability from RESOS has an error below 20 percent for all energies and at all shorter times of the table, from the tables amplitudes and comparison. The entry is empty if there is none.

    The degree of the interpolation is 0. longest is the last time of the run with the same epsilon, and t10 is the largest time with an error of the correlators below 10 percent."""
    import csv
    with open(DATA/"explore_dd_inelastic_amplitudes.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["estimator"] == "resos" and r["degree"] == "0"]
    keys = ("S", "a", "L", "source", "truncation", "delta", "T")
    with open(DATA/"explore_dd_inelastic_comparison.csv", newline="") as fh:
        t10 = {tuple(r[k] for k in keys): r["t10"] for r in csv.DictReader(fh)}
    path = DATA/"explore_dd_inelastic_conclusion.csv"
    if path.exists():
        print(path.name, "exists")
        return
    groups = {}
    for r in rows:
        q = "P_sum" if r["S"] == "2" else "P_transfer"
        if r[q]:
            exact = float(r[q + "_exact"])
            pair = abs(float(r[q])/exact - 1), abs(float(r[q + "_zero"])/exact - 1)
            groups.setdefault((*(r[k] for k in keys), r["eps"]), {}).setdefault(float(r["t_used"]), []).append(pair)
    out = ResultsFile(path, (*keys, "eps"))
    for key, items in sorted(groups.items()):
        t, error, zero = largest_time(items) or ("", "", "")
        out.append(dict(zip((*keys, "eps"), key)) | dict(t_max=t, error_max=error, error_zero=zero, longest=max(items), t10=t10.get(key[:-1], "")))
    print(path.name, len(groups), "rows")


def window(a, L, S):
    out = ResultsFile(DATA/"explore_dd_inelastic_window.csv", ("a", "L", "S", "source", "estimator", "E", "eps", "T", "packet", "degree"))
    out.columns = WINDOW_COLUMNS
    p, source = scattering_params(a, L, S), load_exact(exact_name(a, L, S))[0]
    t_end = float(np.load(exact_name(a, L, S))["t_max"])
    write_rows(out, resos_rows(p, S, source), a=a, L=L, S=S, source="deuteron", estimator="resos")
    write_rows(out, packet_rows(p, S, source, t_end=t_end), a=a, L=L, S=S, source="deuteron", estimator="packet")


PARTS = ("tune", "exact", "window", "truncate", "amplitudes", "summary", "comparison", "conclusion")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in PARTS:
        s = sub.add_parser(name)
        if name in ("summary", "comparison", "conclusion"):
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
            s.add_argument("--truncations", nargs="+", default=["circuit", *TRUNCATIONS, *(x + "+half" for x in HALF)], help="names of rlm3d/dd_truncated.py, and circuit for the exact evolution with the Trotter circuit (L <= 3)")
            s.add_argument("--dt", type=float, default=0.01)
            s.add_argument("--t-max", type=float, default=1.0)
            s.add_argument("--delta", type=float, default=1e-5)
            s.add_argument("--every", type=int, default=2, help="number of steps between two stored times")
            s.add_argument("--seconds", type=float, default=1200.0, help="limit for one truncation, after which the correlators are saved up to the last complete step")
            s.add_argument("--memory", type=float, default=5.0, help="limit of the memory in GB, with the same effect as that of the time")
    args = ap.parse_args()
    if args.part == "truncate":
        for name in args.truncations:
            if name != "circuit":
                parse(name)
        if resource is None:
            print("The limit of the memory is not applied on this system.", file=sys.stderr)
        else:
            resource.setrlimit(resource.RLIMIT_DATA, (int(args.memory*1e9), resource.getrlimit(resource.RLIMIT_DATA)[1]))
        truncate(args.a, args.L, args.S, args.source, args.truncations, args.dt, args.t_max, args.delta, args.seconds, args.every)
        sys.exit()
    if args.part == "tune":
        tune(args.a, args.L)
        sys.exit()
    if args.part == "exact":
        exact(args.a, args.L, args.S, args.shells, args.t_max, args.single)
        sys.exit()
    if args.part == "window":
        window(args.a, args.L, args.S)
        sys.exit()
    if args.part == "amplitudes":
        amplitudes(args.a, args.L, args.S)
        sys.exit()
    {"summary": summary, "comparison": comparison, "conclusion": conclusion}[args.part]()
