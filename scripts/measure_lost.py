"""Record of the vacuum amplitudes that the truncation of the Majorana propagation removes (Stage 15).

    python scripts/measure_lost.py run [--seconds S] [--processes N]   repeat the runs of Stage 14 at l_max = 0
    python scripts/measure_lost.py summary                             comparison of the records with the error

The part run reads the rules and times of data/stage14_error.csv, repeats every run with the record lost of
prop_rows.py, and appends to data/stage15_lost.csv. A run ends at its last time in that file or at the limit of
the time, so that the expensive runs contribute only their earlier times. Items that are in the file are skipped.
The error is that against the exact Trotter evolution of the pair, as in measure_rows.py. The part summary prints
tables and writes no file.

With a_s the amplitudes <0| dO |pair> of the monomials removed in step s and v the source, the columns are

max_err    largest error of the correlator up to t
direct     largest |sum_s a_s . v| up to t. This is the record of the plan, the error without the later evolution
bound      sum_s |a_s|. It is an upper bound of the error if the cutoff is applied only between factors
rss        (sum_s |a_s|^2)^(1/2)
rest       largest |sum_s a_s . U^(t-s) v - error| up to t, where U is the exact step of the pair. This is the part of
           the error that the recorded amplitudes do not contain
hs         square root of the removed Hilbert-Schmidt weight of all rules
difference difference of the correlator from the value in data/stage14_error.csv, which has eight decimals
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_rows import ERROR_FILE, KEYS, scaled_setup  # noqa: E402
from rlm3d import prop_dict, prop_rows  # noqa: E402
from rlm3d.exact2b import PairBasis  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.trotter import trotter_step  # noqa: E402

FILE = ROOT/"data/stage15_lost.csv"
RECORDS = ("direct", "bound", "rss", "hs")


def stage14_runs():
    """The rows of every run at l_max = 0 with the key of the run, without the second copy of a run."""
    runs = {}
    with open(ERROR_FILE, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["l_max"] == "0" and float(row["t"]) > 0:
                runs.setdefault(tuple(row[k] for k in KEYS), {})[float(row["t"])] = row
    return runs


def number(text, kind=float):
    return kind(text) if text else None


def run(job):
    key, rows, seconds = job
    d = SimpleNamespace(**dict(zip(KEYS, key)))
    dt = float(d.dt)
    p, ch, source = scaled_setup(int(d.l_max), int(d.n_r), d.channel, float(d.scale))
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    v = B.vector(source)
    steps = round(max(rows)/dt)
    weight = [0.0]

    def after(k, op, rec):
        weight.append(rec.weight_delta + rec.weight_length + rec.weight_unpaired)

    try:
        c, rec = prop_rows.propagate(
            prop_dict.compile_step(trotter_step(p, dt)), source, p.n_modes, steps, delta=float(d.delta),
            k_max=number(d.k_max, int), max_seconds=seconds, max_rows=2200000, cut=d.cut, after_step=after,
            delta_inner=float(d.delta_inner), u_max=number(d.u_max, int), u_step=number(d.u_step, int),
            lost=[(int(a), int(b)) for a, b in zip(B.a, B.b)])
    except PropagationStopped as stop:
        c, rec = stop.out, stop.record
    c, a = c[:, 0], rec.lost
    n = len(c) - 1
    ket = B.trotter_correlator(v, np.eye(B.dim), dt, n)
    err = ket @ v - c
    evolved = np.zeros(n + 1, complex)
    for s in range(1, n + 1):
        evolved[s:] += ket[:n - s + 1] @ a[s - 1]
    zero, size = np.zeros(1), np.linalg.norm(a, axis=1)
    top = np.maximum.accumulate
    columns = dict(max_err=top(np.abs(err)), direct=top(np.abs(np.concatenate([zero, np.cumsum(a @ v)]))),
                   bound=np.concatenate([zero, np.cumsum(size)]), rss=np.concatenate([zero, np.sqrt(np.cumsum(size**2))]),
                   rest=top(np.abs(evolved - err)), hs=np.sqrt(weight))
    out = []
    for t, row in sorted(rows.items()):
        k = round(t/dt)
        if k <= n:
            old = complex(float(row["c_re"]), float(row["c_im"]))
            out.append(dict(zip(KEYS, key)) | dict(t=t, n_modes=p.n_modes) | {q: f"{x[k]:.4e}" for q, x in columns.items()}
                       | dict(difference=f"{abs(c[k] - old):.1e}"))
    return key, n, steps, out


def summary():
    with open(FILE, newline="") as fh:
        data = list(csv.DictReader(fh))
    print(len(data), "entries, largest difference from Stage 14", max(float(r["difference"]) for r in data))

    def table(title, rows):
        err = np.array([float(r["max_err"]) for r in rows])
        text = []
        for name in RECORDS:
            with np.errstate(divide="ignore"):
                q = np.log(np.array([float(r[name]) for r in rows])/err)
            low, mid, high = np.exp(np.percentile(q, [10, 50, 90])) if np.all(np.isfinite(q)) else [np.nan]*3
            text.append(f"{name} {np.mean(np.abs(q) <= np.log(3)):.2f} ({low:.2g}, {mid:.2g}, {high:.2g}) below {np.mean(q < -1e-6):.2f}")
        rest = np.median([float(r["rest"])/e for r, e in zip(rows, err)])
        print(f"{title} | {len(rows)} | " + " | ".join(text) + f" | rest/err {rest:.1e}")

    def rule(r):
        inner = " inner" if float(r["delta_inner"]) else ""
        return r["cut"] + inner + "".join(f" {k} {r[k]}" for k in ("k_max", "u_max", "u_step") if r[k])

    print("group | entries | record: fraction within a factor of 3 (10, 50, 90 percent of record/error), fraction below the error")
    used = [r for r in data if float(r["max_err"]) > 1e-10]
    table("all", used)
    for n_r in sorted({r["n_r"] for r in used}):
        table(f"N_r = {n_r}", [r for r in used if r["n_r"] == n_r])
    for low, high in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, np.inf)):
        table(f"error {low:g} to {high:g}", [r for r in used if low <= float(r["max_err"]) < high])
    for name in sorted({rule(r) for r in used}):
        table(name, [r for r in used if rule(r) == name])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["run", "summary"])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()
    if args.part == "summary":
        summary()
    else:
        results = ResultsFile(FILE, KEYS + ["t"])
        jobs = []
        for key, rows in stage14_runs().items():
            todo = {t: r for t, r in rows.items() if not results.has(dict(zip(KEYS, key)) | dict(t=t))}
            if todo:
                jobs.append((key, rows, args.seconds))
        jobs.sort(key=lambda j: -max(float(r["wall_time"]) for r in j[1].values()))
        with Pool(args.processes) as pool:
            for key, n, steps, out in pool.imap_unordered(run, jobs):
                for row in out:
                    if not results.has(row):
                        results.append(row)
                print(*key, f"{n} of {steps} steps", flush=True)
