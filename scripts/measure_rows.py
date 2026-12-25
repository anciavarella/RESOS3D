"""Measurements of the Majorana propagation with the engine prop_rows.py (Stage 14).

    python scripts/measure_rows.py error L_MAX N_R [options]   error and rows against time for one rule
    python scripts/measure_rows.py scan L_MAX N_R --rules NAME ... --deltas DELTA ...
                                                               the same for several rules and cutoffs
    python scripts/measure_rows.py speed L_MAX N_R [options]   time of this engine and of the dictionary engine
    python scripts/measure_rows.py ratio                       rows for an error of 0.01, from the results file

The options of a rule are --cut, --delta, --delta-inner, --k-max, --u-max, and --u-step (prop_rows.py). The
cap --u-step is 2 = A by default, and --u-step none switches it off, as in the runs of Stage 14 without this cap.
The part speed switches it off, since the dictionary engine has no such rule. The names of the rules of a scan are
listed in RULES, and they use the value of --u-step unless they set it. Further options are --dt, --steps, --channel, --scale (factor
that multiplies the tuned couplings), --seconds, and --max-rows. All runs use a = 2 fm, omega = 4 MeV, and a
source with C(0) = 1, as measure_dict.py. The errors are those of the correlator against the exact evolution of
the pair with the same Trotter circuit. The results are appended to data/stage14_error.csv and
data/stage14_speed.csv. The part ratio prints a table and writes no file.
"""
import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_dict import TIMES, setup  # noqa: E402
from rlm3d import prop_dict, prop_rows  # noqa: E402
from rlm3d.exact2b import PairBasis  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402
from rlm3d.trotter import trotter_step  # noqa: E402

ERROR_FILE = ROOT/"data/stage14_error.csv"
KEYS = ["l_max", "n_r", "channel", "dt", "scale", "cut", "delta", "delta_inner", "k_max", "u_max", "u_step"]

# Rules of a scan as functions of the cutoff delta. A = 2 is the number of nucleons.
RULES = {
    "rotation": lambda d: dict(cut="rotation"),
    "factor": lambda d: dict(cut="factor"),
    "step": lambda d: dict(cut="step"),
    "step_inner": lambda d: dict(cut="step", delta_inner=d/10),
    "u2": lambda d: dict(cut="rotation", u_max=2),
    "u4": lambda d: dict(cut="rotation", u_max=4),
    "u4_step2": lambda d: dict(cut="rotation", u_max=4, u_step=2),
    "step_inner_u2": lambda d: dict(cut="step", delta_inner=d/10, u_max=2),
    "k4": lambda d: dict(cut="rotation", k_max=4),
    "k6": lambda d: dict(cut="rotation", k_max=6),
    "k8": lambda d: dict(cut="rotation", k_max=8),
}


def scaled_setup(l_max, n_r, channel, scale):
    """Parameters, channel, and source of measure_dict.py with the couplings multiplied by scale.

    The two-body term of the penalty is not changed by scale.
    """
    p, ch, source = setup(l_max, n_r, channel)
    if scale != 1:
        p = replace(p, c_s=tuple(scale*x for x in p.c_s), c_t=tuple(scale*x for x in p.c_t))
    return p, ch, source


def rule(args):
    return dict(cut=args.cut, delta=args.delta, delta_inner=args.delta_inner, k_max=args.k_max,
                u_max=args.u_max, u_step=args.u_step)


def item(args, r):
    return dict(l_max=args.l_max, n_r=args.n_r, channel=args.channel, dt=args.dt, scale=args.scale) | r


class Case:
    """The factors, the source, and the exact correlator of one size, which are used by all rules."""

    def __init__(self, args):
        self.p, ch, self.source = scaled_setup(args.l_max, args.n_r, args.channel, args.scale)
        self.factors = prop_dict.compile_step(trotter_step(self.p, args.dt))
        B = PairBasis(self.p, (0, 2*ch.S_z, 2*ch.T_z))
        v = B.vector(self.source)
        reached = np.abs(B.trotter_correlator(v, np.eye(B.dim), args.dt, 20)[-1]) > 1e-14
        self.pair_states = int(reached.sum())       # amplitudes of the pair that the source reaches
        self.ref = B.trotter_correlator(v, v, args.dt, args.steps)[:, 0]


def measure_error(args, case, r, out):
    """Rows, removed weight, and error against the exact Trotter evolution at the times of TIMES."""
    if out.has(item(args, r)):
        return
    snaps, rows = {}, []

    def after(k, op, rec):
        rows.append(op.rows)
        if any(abs(k*args.dt - t) < 1e-9 for t in TIMES):
            snaps[k] = snapshot(op, rec)

    def snapshot(op, rec):
        lengths = op.lengths()
        return dict(rows=op.rows, mean_rows=round(float(np.mean(rows)), 1), peak_rows=rec.peak_rows,
                    longest=int(lengths.max(initial=0)), mean_length=round(float(lengths.mean()), 3) if op.rows else 0,
                    n_delta=rec.n_delta, n_length=rec.n_length, n_unpaired=rec.n_unpaired,
                    weight_delta=f"{rec.weight_delta:.3e}", weight_length=f"{rec.weight_length:.3e}",
                    weight_unpaired=f"{rec.weight_unpaired:.3e}", row_visits=rec.row_visits)

    stop = ""
    try:
        c, rec = prop_rows.propagate(case.factors, case.source, case.p.n_modes, args.steps, max_rows=args.max_rows,
                                     max_seconds=args.seconds, after_step=after, **r)
    except PropagationStopped as e:
        c, rec, stop = e.out, e.record, type(e).__name__
    c = c[:, 0]
    last = len(c) - 1
    if stop and last not in snaps:      # the last complete step of a run that was stopped, without the lengths
        blank = dict.fromkeys(("longest", "mean_length", "n_delta", "n_length", "n_unpaired", "weight_delta",
                               "weight_length", "weight_unpaired", "row_visits"), "")
        snaps[last] = dict(rows=rows[-1] if rows else "", mean_rows=round(float(np.mean(rows)), 1) if rows else "",
                           peak_rows=rec.peak_rows) | blank
    for k, snap in sorted(snaps.items()):
        err = np.abs(c[:k + 1] - case.ref[:k + 1])
        out.append(item(args, r) | dict(
            t=round(k*args.dt, 6), n_modes=case.p.n_modes, pair_states=case.pair_states) | snap | dict(
            err=f"{err[-1]:.3e}", max_err=f"{err.max():.3e}", c_re=round(c[k].real, 8), c_im=round(c[k].imag, 8),
            ref_re=round(case.ref[k].real, 8), ref_im=round(case.ref[k].imag, 8), stopped=stop,
            wall_time=round(rec.wall_time, 1)))
    err = np.abs(c - case.ref[:len(c)]).max()
    print(item(args, r), stop, f"{rec.wall_time:.1f} s, steps {last}, rows {rec.final_rows}, error {err:.2e}",
          flush=True)


def measure_speed(args):
    """Time of the two engines at equal truncation. The kernels are compiled before the measurement."""
    out = ResultsFile(ROOT/"data/stage14_speed.csv", KEYS + ["steps"])
    r = rule(args) | dict(u_step=None)
    if out.has(item(args, r) | dict(steps=args.steps)):
        return
    case = Case(args)
    n = case.p.n_modes
    prop_rows.propagate(case.factors, case.source, n, 1, **r)
    start = time.perf_counter()
    c, rec = prop_rows.propagate(case.factors, case.source, n, args.steps, **r)
    t_rows = time.perf_counter() - start
    start = time.perf_counter()
    c_d, rec_d = prop_dict.propagate(case.factors, case.source, n, args.steps, delta=args.delta, k_max=args.k_max,
                                     cut=args.cut)
    t_dict = time.perf_counter() - start
    out.append(item(args, r) | dict(
        steps=args.steps, n_modes=n, rotations=sum(map(len, case.factors)), final_rows=rec.final_rows,
        peak_rows=rec.peak_rows, row_visits=rec.row_visits, n_anti=rec.n_anti, n_created=rec.n_created,
        seconds_rows=f"{t_rows:.3f}", seconds_dict=f"{t_dict:.2f}", ratio=round(t_dict/t_rows, 1),
        visits_per_second=f"{rec.row_visits/t_rows:.2e}", difference=f"{np.abs(c - c_d).max():.1e}",
        same_rows=rec.final_rows == rec_d.final_rows and rec.n_delta == rec_d.n_delta))
    print(item(args, r), f"rows {t_rows:.3f} s, dictionary {t_dict:.2f} s, ratio {t_dict/t_rows:.1f}", flush=True)


def ratio(args):
    """Mean number of rows for a largest error of 0.01, divided by the number of amplitudes of the pair.

    For every size and rule the runs with different delta are interpolated in the logarithms of the error and of
    the mean number of rows up to the time t. If no run reaches the error, the largest number of rows that was
    tested is printed with the sign >. The error is not a monotonic function of the rows where it is of order one.
    Therefore, the run with the smallest error and the run with the most rows are both listed.
    """
    with open(ERROR_FILE, newline="") as fh:
        data = list(csv.DictReader(fh))
    groups = {}
    for row in data:
        if not row["mean_rows"]:        # a run that was stopped in its first step
            continue
        d, inner = float(row["delta"]), float(row["delta_inner"])
        name = (row["cut"] + (f" inner {inner/d:g}" if inner else "") + (f" k {row['k_max']}" if row["k_max"] else "")
                + (f" u {row['u_max']}" if row["u_max"] else "") + (f" u_step {row['u_step']}" if row["u_step"] else ""))
        key = (int(row["l_max"]), int(row["n_r"]), row["channel"], row["dt"], row["scale"], name, float(row["t"]))
        groups.setdefault(key, []).append((d, float(row["max_err"]), float(row["mean_rows"]), int(row["pair_states"])))
    print("l_max n_r channel dt scale | rule | t | runs | rows for the error | R | smallest error (rows) | error of the most rows (rows)")
    for key in sorted(groups):
        if key[-1] not in args.times:
            continue
        runs = sorted(groups[key], reverse=True)
        err, rows, states = np.array([x[1] for x in runs]), np.array([x[2] for x in runs]), runs[0][3]
        best, most = err.argmin(), rows.argmax()
        if err.min() > args.error:
            text = f"> {rows[most]:.3g} | > {rows[most]/states:.3g}"
        else:
            i = int(np.argmax(err <= args.error))
            if i == 0:
                text = f"< {rows[0]:.3g} | < {rows[0]/states:.3g}"
            else:
                w = (np.log(args.error) - np.log(err[i - 1]))/(np.log(err[i]) - np.log(err[i - 1]))
                x = float(np.exp(np.log(rows[i - 1]) + w*(np.log(rows[i]) - np.log(rows[i - 1]))))
                text = f"{x:.3g} | {x/states:.3g}"
        print(*key[:5], "|", key[5], "|", key[6], "|", len(runs), "|", text, "|", f"{err[best]:.2e} ({rows[best]:.3g})",
              "|", f"{err[most]:.2e} ({rows[most]:.3g})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["error", "scan", "speed", "ratio"])
    ap.add_argument("l_max", type=int, nargs="?")
    ap.add_argument("n_r", type=int, nargs="?")
    ap.add_argument("--cut", choices=prop_rows.CUTS, default="rotation")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--delta-inner", type=float, default=0.0)
    ap.add_argument("--k-max", type=int)
    ap.add_argument("--u-max", type=int)
    ap.add_argument("--u-step", type=lambda x: None if x == "none" else int(x), default=2)
    ap.add_argument("--rules", nargs="+", choices=list(RULES), default=["rotation"])
    ap.add_argument("--deltas", type=float, nargs="+", default=[1e-4])
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--channel", choices=list(CHANNELS), default="3S1")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--max-rows", type=int, default=2000000)
    ap.add_argument("--times", type=float, nargs="+", default=[0.2, 1.0], help="times of the part ratio")
    ap.add_argument("--error", type=float, default=0.01, help="error of the part ratio")
    args = ap.parse_args()
    if args.part == "ratio":
        ratio(args)
    elif args.l_max is None or args.n_r is None:
        ap.error("L_MAX and N_R are required")
    elif args.part == "speed":
        measure_speed(args)
    else:
        results, case = ResultsFile(ERROR_FILE, KEYS), Case(args)
        if args.part == "error":
            measure_error(args, case, rule(args), results)
        else:
            for name in args.rules:
                for d in args.deltas:
                    r = dict(cut="rotation", delta=d, delta_inner=0.0, k_max=None, u_max=None, u_step=args.u_step) | RULES[name](d)
                    measure_error(args, case, r, results)
