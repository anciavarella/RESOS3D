"""Measurements of the replacement of removed Majorana monomials by a mean field (rlm3d/prop_mean_field.py).

    python scripts/measure_mean_field.py scan L_MAX N_R --rules NAME ... --deltas DELTA ... [options]
    python scripts/measure_mean_field.py ratio [--times T ...] [--error E]

The part scan appends to data/explore_mean_field.csv, and rows that are in the file are skipped. The names of the
rules are listed in RULES. Further options are --dt, --steps, --channel, --seconds, --max-rows, and --processes (number
of runs at the same time). All runs use a = 2 fm, omega = 4 MeV, a source with C(0) = 1, the cutoff after every
rotation, and the cap u <= 2 at the end of a step. The errors are those of the correlator against the exact evolution
of the pair with the same Trotter circuit, as in measure_rows.py. The column direct is the record |sum_s a_s . v| of the
removed vacuum amplitudes (Stage 15), as its largest value up to t. The part ratio prints the number of rows for the
error E and writes no file.
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_dict import TIMES  # noqa: E402
from measure_rows import Case  # noqa: E402
from rlm3d.exact2b import PairBasis  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.prop_mean_field import propagate  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402

FILE = ROOT/"data/explore_mean_field.csv"
KEYS = ["l_max", "n_r", "channel", "dt", "rule", "delta"]

RULES = {
    "delete": dict(),
    "delete_uf": dict(u_factor=True),
    "delete_u4": dict(u_max=4),
    "mean": dict(replace="mean"),
    "mean_uf": dict(replace="mean", u_factor=True),
    "mean_u4": dict(replace="mean", u_factor=True, u_max=4),
    "first_uf": dict(replace="first", u_factor=True),
    "rotated_uf": dict(replace="rotated", u_factor=True),
    "merge_uf": dict(replace="merge", u_factor=True),
    "paired": dict(local="paired"),
    "paired_mean": dict(local="paired", replace="mean"),
    "paired_rotated": dict(local="paired", replace="rotated"),
    "all": dict(local="all"),
    "all_rotated": dict(local="all", replace="rotated"),
}
# the length cap with the deletion and with the replacements
for _k in (2, 4, 6, 8):
    RULES[f"k{_k}_delete"] = dict(k_max=_k, u_factor=True)
    for _r in ("mean", "first", "rotated"):
        RULES[f"k{_k}_{_r}"] = dict(k_max=_k, replace=_r, u_factor=True)
# reference fields other than the vacuum
for _f in (0.001, 0.01, 0.05, 0.1, 0.25, 0.4):
    RULES[f"field{_f}"] = dict(replace="mean", field=_f, u_factor=True)
    RULES[f"first_field{_f}"] = dict(replace="first", field=_f, u_factor=True)


def run(job):
    args, name, delta = job
    case = Case(args)
    ch = CHANNELS[args.channel]
    B = PairBasis(case.p, (0, 2*ch.S_z, 2*ch.T_z))
    v = B.vector(case.source)
    snaps, rows = {}, []

    def after(k, op, rec):
        rows.append(op.rows)
        if any(abs(k*args.dt - t) < 1e-9 for t in TIMES) or k == args.steps:
            snaps[k] = snapshot(rec)

    def snapshot(rec):
        return dict(rows=rows[-1], mean_rows=round(float(np.mean(rows)), 1), peak_rows=rec.peak_rows, n_delta=rec.n_delta,
                    n_length=rec.n_length, n_replaced=rec.n_replaced, abs_replaced=f"{rec.abs_replaced:.3e}",
                    row_visits=rec.row_visits)

    stop = ""
    try:
        c, rec = propagate(case.factors, case.source, case.p.n_modes, args.steps, delta=delta, max_rows=args.max_rows,
                           max_seconds=args.seconds, after_step=after, lost=[(int(a), int(b)) for a, b in zip(B.a, B.b)],
                           **RULES[name])
    except PropagationStopped as e:
        c, rec, stop = e.out, e.record, type(e).__name__
    c, last = c[:, 0], len(c) - 1
    if stop and last and last not in snaps:     # the last complete step. The other columns contain the step that was stopped
        snaps[last] = dict(rows=rows[-1], mean_rows=round(float(np.mean(rows)), 1), peak_rows=rec.peak_rows, n_delta="",
                           n_length="", n_replaced="", abs_replaced="", row_visits="")
    err = np.maximum.accumulate(np.abs(c - case.ref[:last + 1]))
    direct = np.maximum.accumulate(np.abs(np.concatenate([[0], np.cumsum(rec.lost @ v)])))
    head = dict(l_max=args.l_max, n_r=args.n_r, channel=args.channel, dt=args.dt, rule=name, delta=delta)
    out = [head | dict(t=round(k*args.dt, 6), n_modes=case.p.n_modes, pair_states=case.pair_states) | s | dict(
        max_err=f"{err[k]:.3e}", direct=f"{direct[k]:.3e}", c_re=round(c[k].real, 8), c_im=round(c[k].imag, 8), stopped=stop,
        wall_time=round(rec.wall_time, 1)) for k, s in sorted(snaps.items())]
    if not out:     # a run that was stopped in its first step
        out = [head | dict(t=0.0, n_modes=case.p.n_modes, pair_states=case.pair_states, rows="", mean_rows="",
                           peak_rows=rec.peak_rows, n_delta="", n_length="", n_replaced="", abs_replaced="", row_visits="",
                           max_err="", direct="", c_re="", c_im="", stopped=stop, wall_time=round(rec.wall_time, 1))]
    print(name, delta, stop, f"{rec.wall_time:.1f} s, steps {last}, mean rows {np.mean(rows or [0]):.4g}, peak {rec.peak_rows}, "
          f"error {err[-1]:.2e}, direct {direct[-1]:.1e}", flush=True)
    return out


def ratio(args):
    """Mean rows for the error, interpolated in the logarithms, and the run with the smallest error."""
    groups = {}
    with open(FILE, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["mean_rows"] and float(r["t"]) in args.times:
                key = (int(r["l_max"]), int(r["n_r"]), r["channel"], r["dt"], float(r["t"]), r["rule"])
                groups.setdefault(key, []).append((float(r["delta"]), float(r["max_err"]), float(r["mean_rows"]),
                                                   int(r["peak_rows"]), int(r["pair_states"]), float(r["direct"])))
    print("l_max n_r channel dt t | rule | rows for the error | R | delta: error (mean rows, peak, record/error)")
    for key in sorted(groups):
        runs = sorted(groups[key], reverse=True)
        err, rows, states = np.array([x[1] for x in runs]), np.array([x[2] for x in runs]), runs[0][4]
        good = err <= args.error
        text = "not reached |"
        if good.any():
            i = int(np.argmax(good))
            x = rows[0]
            if i:
                w = np.log(args.error/err[i - 1])/np.log(err[i]/err[i - 1])
                x = float(np.exp(np.log(rows[i - 1]) + w*np.log(rows[i]/rows[i - 1])))
            text = f"{'' if i else '< '}{x:.3g} | {x/states:.3g}"
        print(*key[:5], "|", key[5], "|", text, "|", "; ".join(
            f"{d:g}: {e:.1e} ({m:.3g}, {p}, {q/max(e, 1e-99):.2g})" for d, e, m, p, _, q in runs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["scan", "ratio"])
    ap.add_argument("l_max", type=int, nargs="?")
    ap.add_argument("n_r", type=int, nargs="?")
    ap.add_argument("--rules", nargs="+", choices=list(RULES), default=["mean_uf"])
    ap.add_argument("--deltas", type=float, nargs="+", default=[1e-4])
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--channel", choices=list(CHANNELS), default="3S1")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--max-rows", type=int, default=2000000)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--times", type=float, nargs="+", default=[1.0], help="times of the part ratio")
    ap.add_argument("--error", type=float, default=0.01, help="error of the part ratio")
    args = ap.parse_args()
    args.scale = 1.0        # the couplings are not multiplied by a factor (Case of measure_rows.py)
    if args.part == "ratio":
        ratio(args)
    elif args.l_max is None or args.n_r is None:
        ap.error("L_MAX and N_R are required")
    else:
        results = ResultsFile(FILE, KEYS)
        jobs = [(args, r, d) for d in args.deltas for r in args.rules if not results.has(
            dict(l_max=args.l_max, n_r=args.n_r, channel=args.channel, dt=args.dt, rule=r, delta=d))]
        with Pool(args.processes) as pool:
            for rows in pool.imap_unordered(run, jobs):
                for row in rows:
                    results.append(row)
