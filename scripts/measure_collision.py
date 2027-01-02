"""Collisions of two deuterons and of two nuclei of helium-4 with exact evolution, TDHF, and time-dependent coupled cluster (TDHF_TDCC_PLAN.md).

    python scripts/measure_collision.py exact A_FM L Q W [--t-max T] [--dt DT] [--single] [--no-structure]
    python scripts/measure_collision.py tdhf A_FM L Q W [--start determinant|minimum]
    python scripts/measure_collision.py tdcc A_FM L Q W [--form fixed|mean-field|adaptive] [--dt DT]
    python scripts/measure_collision.py summary

exact    evolves two deuterons with S = 2 and each of them alone and saves the observables in data/explore_collision_dd_a<a>_L<L>_q<Q>_W<W>_exact.npz. Unless --no-structure is given, the amplitudes T_1 to T_4 are extracted from the exact state at
         every stored time with the determinant of the largest weight, and the observables of the states with T_1 and T_2 alone are saved with the names two_* (norm of |Psi>) and left_* (left state with the exact Lambda_1 and Lambda_2)
tdhf     the same observables from TDHF. --start minimum uses the product state with the lowest energy for each deuteron
tdcc     the same observables from coupled cluster, with the names of <Psi~| O |Psi> and with two_* for the normalized state |Psi>
summary  compares all files with the exact ones and writes data/explore_collision_dd_error.csv

Q is the momentum of every nucleon in fm^-1 and W the width of the packets in fm. The last time is by default 1.25 times the time in which each nucleus moves by half of the box with the group velocity of the bound state.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.cluster_amplitudes import amplitudes, largest_determinant, left_state, natural_orbitals, removed_norms, right_state  # noqa: E402
from rlm3d.collision_box import (TwoDeuterons, centers, deuteron_bound, deuteron_box, deuteron_observables, deuteron_packet, evolve_deuteron, overlap, pair_functions, pair_states)  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.tdcc import Evolution, deuteron_amplitudes  # noqa: E402
from rlm3d.tdhf import TDHF, boosted  # noqa: E402

DATA = ROOT/"data"
KEYS = ("density", "current", "momentum", "energy", "mean", "variance", "half", "pairs", "norm", "n_bound", "two_bound")
STEPS = {4.0: 0.02, 3.0: 0.02, 2.0: 0.01}


def velocity(a, q):
    """Group velocity of the deuteron in fm MeV for the momentum q of every nucleon along z, from the bound state in a box with 24 sites along z and the energy of the pair in the other directions."""
    from scipy.optimize import brentq
    b = deuteron_box(a, 4)
    k = 2*np.pi*np.arange(24)/24
    e = 2*b.t*(1 - np.cos(k))

    def energy(K):
        pair = (2*e[:, None, None] + 2*e[None, :, None] + 2*b.t*(2 - np.cos(k) - np.cos(K - k))[None, None]).ravel()
        low = pair.min()
        return low - brentq(lambda x: b.coupling*np.mean(1/(low - x - pair)) - 1, 1e-9, 2*abs(b.coupling))
    K, d = 2*q*a, 1e-3
    return (energy(K + d) - energy(K - d))/(2*d)*a, energy(K) - energy(0)


def times(args):
    v, e = velocity(args.a, args.q)
    T = args.t_max or 1.25*args.L*args.a/2/v
    n = max(1, round(T/args.outputs/args.dt))             # steps between two stored times
    return v, e, n, np.arange(args.outputs + 1)*n*args.dt


def name(args, ending):
    return DATA/f"explore_collision_dd_a{args.a:g}_L{args.L}_q{args.q:g}_W{args.W:g}_{ending}.npz"


def start(args):
    box = deuteron_box(args.a, args.L)
    (A, part), (B, _) = (deuteron_packet(box, z, s*args.q, args.W) for z, s in zip(centers(box), (1, -1)))
    return box, A, B, part


def collect(rows, prefix=""):
    """Arrays over the times of the observables of KEYS."""
    return {prefix + k: np.array([r[k] for r in rows]) for k in KEYS if all(k in r for r in rows)}


def exact(args):
    out = name(args, "exact")
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    v, e, n, t = times(args)
    box, A, B, part = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    psi, norm = S.product(A, B, np.complex64 if args.single else complex)
    print(f"{out.name}: v = {v:.2f} fm MeV, energy of the motion {2*e:.2f} MeV, bound part {part:.3f}, norm {norm:.3f}, T = {t[-1]:.2f}", flush=True)
    rows, one, two, structure, both, left, det = [], [], [], [], [], [], None
    for k in range(len(t)):
        if k:
            S.evolve(psi, args.dt, n)
            A, B = (evolve_deuteron(box, M, args.dt, n) for M in (A, B))
        rows.append(S.observables(psi, phi=phi))
        for M, r in ((A, one), (B, two)):
            r.append(dict(deuteron_observables(box, M), n_bound=deuteron_bound(M, phi)))
        if args.structure:
            det, w = largest_determinant(S, psi, previous=det, starts=args.starts)
            amps = amplitudes(S, psi, det.conj())
            ket = right_state(S, amps["R"], amps["T"], psi.dtype)
            both.append(S.observables(ket, phi=phi))
            if args.L < 6:
                left.append(S.observables(ket, left_state(S, amps["L"], amps["l1"], amps["l2"], amps["T"], psi.dtype), phi if args.L < 5 else None))
            norms, ket = removed_norms(S, psi, amps, ket)
            del ket
            separate = [np.linalg.svd(M, compute_uv=False)[0]**2 for M in (A, B)]
            structure.append([w.max(), w[0], np.prod(separate), *norms, np.linalg.norm(amps["l2"])])
        r = rows[-1]
        print(f"t={t[k]:.3f} variance={r['variance']:.4f} isolated={one[-1]['variance'] + two[-1]['variance']:.4f} two_bound={r['two_bound']:.4f} overlap={overlap(box, one[-1]['density'], two[-1]['density']):.2f}"
              + (f" weight={w.max():.3f} norms={np.round(norms, 3)} T1T2: variance={both[-1]['variance']:.4f} two_bound={both[-1]['two_bound']:.4f} left variance={left[-1]['variance'] if left else np.nan:.4f}" if args.structure else "") + f" {time.time() - begin:.0f}s", flush=True)
    extra = dict(structure=np.array(structure), **collect(both, "two_"), **collect(left, "left_")) if args.structure else {}
    save_new(out, t=t, dt=args.dt, velocity=v, motion=2*e, bound_part=part, overlap_norm=norm, single=args.single, seconds=time.time() - begin, **collect(rows), **collect(one, "A_"), **collect(two, "B_"), **extra)


def tdhf(args):
    out = name(args, "tdhf-" + args.start)
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    hf, one = TDHF(box, (0, 0, 1, 1)), TDHF(box, (0, 1))
    if args.start == "determinant":
        y = largest_determinant(S, S.product(A, B, np.complex64 if args.single else complex)[0])[0]
        single = [deuteron_amplitudes(M)[0] for M in (A, B)]
    else:
        single = []
        for z, s in zip(centers(box), (1, -1)):
            z = np.floor(z + 0.5)                           # the minimum is localized at a site
            d = (box.x - np.array([args.L//2, args.L//2, z]) + args.L/2) % args.L - args.L/2
            f, E = one.minimum(np.exp(-(d**2).sum(axis=1)) + 1e-4)
            single.append(boosted(box, f, z, s*args.q))
        print(f"energy of the product state of one deuteron {E:.3f} MeV", flush=True)
        y = np.array([single[0][0], single[1][0], single[0][1], single[1][1]])
        for k in (0, 2):
            y[k:k + 2] = np.linalg.qr(y[k:k + 2].T)[0].T
    steps, rows, alone = args.refine*n, [], [[], []]
    for k in range(len(t)):
        if k:
            y = hf.evolve(y, args.dt/args.refine, steps)
            single = [one.evolve(x, args.dt/args.refine, steps) for x in single]
        r = hf.observables(y)
        if args.L < 6:
            r.update({k: v for k, v in S.observables(right_state(S, y, np.zeros((4, box.N)*2), np.complex64), phi=phi).items() if k in ("two_bound", "n_bound")})
        rows.append(r)
        for x, a in zip(single, alone):
            a.append(one.observables(x))
        print(f"t={t[k]:.3f} variance={r['variance']:.4f} isolated={alone[0][-1]['variance'] + alone[1][-1]['variance']:.4f} energy={r['energy']:.3f} two_bound={r.get('two_bound', np.nan):.4f}", flush=True)
    save_new(out, t=t, seconds=time.time() - begin, **collect(rows), **collect(alone[0], "A_"), **collect(alone[1], "B_"))


def tdcc(args):
    out = name(args, "tdcc-" + args.form + (f"_dt{args.dt_cc:g}" if args.dt_cc else ""))
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    cc, one = Evolution(box, (0, 0, 1, 1), args.form), Evolution(box, (0, 1), args.form)
    psi = S.product(A, B, np.complex64 if args.single else complex)[0]
    orbitals = natural_orbitals(S.density(psi))[0] if args.form == "adaptive" else largest_determinant(S, psi)[0]
    a = amplitudes(S, psi, orbitals.conj())
    del psi
    y, single = cc.initial(a["R"], a["L"], a["T"], a["l1"], a["l2"]), []
    for M in (A, B):
        R, L, T, l2 = deuteron_amplitudes(M)
        single.append(one.initial(R, L, T, None, l2))
    m = max(1, round(n*args.dt/args.dt_cc)) if args.dt_cc else n
    step, rows, full, record, alone, spent, stopped = t[1]/m, [], [], [], [[], []], 0.0, ""
    for k in range(len(t)):
        if k:
            first = time.time()
            with np.errstate(all="ignore"):
                try:
                    y = cc.evolve(y, step, m)
                except np.linalg.LinAlgError:
                    stopped = "singular"
            spent += time.time() - first
            size = max(np.abs(x).max() for x in y.values())
            if stopped or not np.isfinite(size) or size > 1e3:
                stopped = stopped or "diverged"
                print(f"t={t[k]:.3f} {stopped}", flush=True)
                break
            single = [one.evolve(x, step, m) for x in single]
        rows.append(cc.observables(y))
        for x, r in zip(single, alone):
            r.append(one.observables(x))
        if args.L < 6:
            R, _, T, _, _ = cc.functions(y)
            full.append(S.observables(right_state(S, R, T, np.complex64 if args.L > 4 else complex), phi=phi))
        record.append(list(cc.record(y).values()) + [getattr(cc, "gap", np.nan)])
        r = rows[-1]
        print(f"t={t[k]:.3f} variance={r['variance']:.4f} energy={r['energy']:.4f} record={np.round(record[-1], 3)}"
              + (f" state: variance={full[-1]['variance']:.4f} two_bound={full[-1]['two_bound']:.4f}" if full else "") + f" {time.time() - begin:.0f}s", flush=True)
    save_new(out, t=t[:len(rows)], step=step, stopped=stopped, seconds=spent, record=np.array(record), **collect(rows), **collect(full, "two_"), **collect(alone[0], "A_"), **collect(alone[1], "B_"))


def distance(x, y):
    """Sum of the magnitudes of the difference over all but the first index."""
    d = np.abs(np.asarray(x) - np.asarray(y))
    return d if d.ndim == 1 else d.reshape(len(d), -1).sum(axis=1)


def compare(ex, f, prefix=""):
    """For every observable the error relative to the largest change that the collision causes up to the same time, and the change itself.

    The change is the difference between the exact value and the sum of the values of the two isolated deuterons. For two_bound the value without a collision is the product of the bound parts."""
    out = {}
    for k in ("variance", "two_bound", "density", "current", "momentum", "pairs"):
        if prefix + k not in f:
            continue
        x = ex[k]
        base = ex["A_n_bound"]*ex["B_n_bound"] if k == "two_bound" else ex["A_" + k] + ex["B_" + k]
        m = len(f["t"])
        change = np.maximum.accumulate(distance(x, base))
        out[k] = distance(f[prefix + k], x[:m])/change[:m], change
    return out


def largest_time(t, error, limit):
    """The largest time up to which the error is below the limit at all stored times."""
    bad = np.flatnonzero(~(error <= limit))
    return t[-1] if not len(bad) else (t[bad[0] - 1] if bad[0] else -1.0)


def intervals(ex):
    """The overlap of the isolated packets along z at every time, and 0, 1, and 2 for the times before, during, and after the overlap of at least one half."""
    f = np.minimum(ex["A_density"], ex["B_density"]).sum(axis=1)/2
    k = np.arange(len(f))
    top = np.argmax(f)
    kind = np.where(f >= 0.5, 1, np.where(k < top, 0, 2))
    return f, kind


def summary(args):
    out = ResultsFile(DATA/"explore_collision_dd_error.csv", ("a", "L", "q", "W", "method", "values", "observable"))
    for file in sorted(DATA.glob("explore_collision_dd_a*_exact.npz")):
        stem = file.stem[len("explore_collision_dd_"):-len("_exact")]
        a, L, q, W = (float(x[1:]) for x in stem.split("_"))
        ex = dict(np.load(file))
        f, kind = intervals(ex)
        runs = [("T1T2", dict(ex), p) for p in ("two_", "left_") if p + "variance" in ex]
        for other in sorted(DATA.glob(f"explore_collision_dd_{stem}_td*.npz")):
            d = dict(np.load(other))
            method = other.stem[len("explore_collision_dd_" + stem) + 1:]
            runs += [(method, d, p) for p in ("", "two_") if p + "variance" in d]
            if "A_variance" in d and "B_variance" in d:          # the effect of the collision within the method
                pass
        for method, d, p in runs:
            for k, (error, change) in compare(ex, d, p).items():
                row = dict(a=a, L=int(L), q=q, W=W, method=method, values={"": "expectation", "two_": "state", "left_": "left state"}[p], observable=k)
                if out.has(row):
                    continue
                m = len(error)
                part = lambda i: f"{error[kind[:m] == i].max():.4g}" if (kind[:m] == i).any() else ""
                out.append(dict(row, t10=f"{largest_time(d['t'], error, 0.1):.4g}", t20=f"{largest_time(d['t'], error, 0.2):.4g}", before=part(0), during=part(1), after=part(2), last=f"{error[-1]:.4g}", T=f"{d['t'][-1]:.4g}",
                                T_exact=f"{ex['t'][-1]:.4g}", change=f"{change[-1]:.4g}", overlap_first=f"{f[0]:.3f}", overlap_last=f"{f[-1]:.3f}", stopped=str(d.get("stopped", ""))))
    print(out.path.read_text())


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    P.add_argument("part", choices=["exact", "tdhf", "tdcc", "summary"])
    for x, kind in (("a", float), ("L", int), ("q", float), ("W", float)):
        P.add_argument(x, type=kind, nargs="?")
    P.add_argument("--t-max", type=float)
    P.add_argument("--dt", type=float)
    P.add_argument("--dt-cc", type=float, help="step of coupled cluster if it differs from --dt")
    P.add_argument("--outputs", type=int, default=16)
    P.add_argument("--starts", type=int, default=6)
    P.add_argument("--refine", type=int, default=2, help="number of steps of TDHF for one step of the exact evolution")
    P.add_argument("--single", action="store_true")
    P.add_argument("--no-structure", dest="structure", action="store_false")
    P.add_argument("--start", default="determinant", choices=["determinant", "minimum"])
    P.add_argument("--form", default="adaptive", choices=["fixed", "mean-field", "adaptive"])
    A = P.parse_args()
    if A.dt is None and A.a:
        A.dt = STEPS[A.a]
    dict(exact=exact, tdhf=tdhf, tdcc=tdcc, summary=summary)[A.part](A)
