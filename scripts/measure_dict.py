"""Measurements with the dictionary engine (Stage 3).

    python scripts/measure_dict.py error L_MAX N_R [options]   error and rows against time
    python scripts/measure_dict.py rows L_MAX N_R [options]    rows touched by each rotation
    python scripts/measure_dict.py bound                       number of monomials without truncation

Options are --delta, --k-max, --dt, --steps, --channel, --cut, and --seconds. All runs use a = 2 fm,
omega = 4 MeV, and the tuned couplings. The source is normalized so that C(0) = 1. The results are
appended to data/stage3_error.csv, data/stage3_rows.csv, and data/stage3_bound.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import Params  # noqa: E402
from rlm3d.exact2b import PairBasis  # noqa: E402
from rlm3d.hamiltonian import hamiltonian_terms  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.majorana import majorana_form  # noqa: E402
from rlm3d.prop_dict import compile_step, normalized_source, propagate, to_mask  # noqa: E402
from rlm3d.records import PropagationStopped  # noqa: E402
from rlm3d.sources import CHANNELS, pair_source  # noqa: E402
from rlm3d.trotter import trotter_step  # noqa: E402
from rlm3d.tuning import wigner_couplings  # noqa: E402

TIMES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)


def setup(l_max, n_r, name):
    p = wigner_couplings(Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
    ch = CHANNELS[name]
    return p, ch, normalized_source(pair_source(p, ch, weight=ch.coupling(p)))[0]


def run(args, p, source, **kw):
    """Correlator of the complete steps, the record, and the reason for an early end."""
    f = compile_step(trotter_step(p, args.dt))
    try:
        out, rec = propagate(f, source, p.n_modes, args.steps, delta=args.delta, k_max=args.k_max,
                             cut=args.cut, max_rows=2000000, max_seconds=args.seconds, **kw)
        return out[:, 0], rec, "", f
    except PropagationStopped as e:
        return e.out[:, 0], e.record, type(e).__name__, f


def item(args):
    return dict(l_max=args.l_max, n_r=args.n_r, channel=args.channel, dt=args.dt, cut=args.cut,
                delta=args.delta, k_max=args.k_max)


def measure_error(args):
    """Rows, removed weight, and error against the exact Trotter evolution at a set of times."""
    keys = list(item(args))
    out = ResultsFile(ROOT/"data/stage3_error.csv", keys)
    if out.has(item(args)):
        return
    p, ch, source = setup(args.l_max, args.n_r, args.channel)
    snaps = {}

    def after(k, op, rec):
        if any(abs(k*args.dt - t) < 1e-9 for t in TIMES):
            snaps[k] = (len(op), rec.peak_rows, max(A.bit_count() for A in op),
                        np.mean([A.bit_count() for A in op]), rec.weight_delta, rec.weight_length,
                        rec.abs_delta)

    c, rec, stop, f = run(args, p, source, after_step=after)
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    v = B.vector(source)
    ref = B.trotter_correlator(v, v, args.dt, max(len(c) - 1, 1))[:, 0]
    for k, (rows, peak, longest, mean, wd, wl, ad) in snaps.items():
        err = np.abs(c[:k + 1] - ref[:k + 1])
        out.append(item(args) | dict(
            t=round(k*args.dt, 6), rows=rows, peak_rows=peak, longest=longest,
            mean_length=round(mean, 3), weight_delta=f"{wd:.3e}", weight_length=f"{wl:.3e}",
            abs_delta=f"{ad:.3e}", err=f"{err[-1]:.3e}", max_err=f"{err.max():.3e}",
            c_re=round(c[k].real, 8), c_im=round(c[k].imag, 8), ref_re=round(ref[k].real, 8),
            ref_im=round(ref[k].imag, 8), stopped=stop, wall_time=round(rec.wall_time, 1)))
    print(item(args), stop, f"{rec.wall_time:.1f} s, steps {len(c) - 1}", flush=True)


def measure_rows(args):
    """Fractions of rows that are touched by the rotations of one step, for the steps in TIMES."""
    out = ResultsFile(ROOT/"data/stage3_rows.csv", list(item(args)))
    if out.has(item(args)):
        return
    p, _, source = setup(args.l_max, args.n_r, args.channel)
    data, hist = {}, {}
    wanted = {round(t/args.dt) - 1 for t in TIMES if abs(t/args.dt - round(t/args.dt)) < 1e-9}
    shell = (1 << 2*p.modes_per_radius) - 1

    def monitor(k, i, g, op, n_anti, n_new):
        if k not in wanted:
            return
        n = len(op) - n_new
        share = near = mask = 0
        shells = sum(shell << 2*p.modes_per_radius*r for r in range(p.n_r)
                     if g.mask >> 2*p.modes_per_radius*r & shell)
        for A in op:
            mask |= A
            share += (A & g.mask) != 0
            near += (A & shells) != 0
        data.setdefault(k, []).append((n, n_anti, n_new, share/len(op), near/len(op),
                                       mask & g.mask == 0))

    def after(k, op, rec):
        if k - 1 in wanted:
            hist[k - 1] = np.bincount([A.bit_count() for A in op])

    c, rec, stop, f = run(args, p, source, monitor=monitor, after_step=after)
    for k in hist:
        n, anti, new, share, near, skip = np.array(data[k], dtype=float).T
        out.append(item(args) | dict(
            t=round((k + 1)*args.dt, 6), n_modes=p.n_modes, rotations=len(n), mean_rows=round(n.mean()),
            no_change=round(np.mean(anti == 0), 4), no_new=round(np.mean(new == 0), 4),
            mask_skip=round(np.mean(skip), 4), anti_fraction=round(np.mean(anti/n), 5),
            share_fraction=round(np.mean(share), 5), shell_fraction=round(np.mean(near), 5),
            lengths=" ".join(f"{m}:{x}" for m, x in enumerate(hist[k]) if x), stopped=stop))
    print("rows", item(args), stop, f"{rec.wall_time:.1f} s, steps {len(c) - 1}", flush=True)


def measure_bound():
    """Dimension 2^rank of the products of the generators of H, which bounds the number of rows.

    Every stored monomial is a product of one monomial of the source and of generators, and the
    products of two monomials of the source are in the same group for the cases listed.
    """
    out = ResultsFile(ROOT/"data/stage3_bound.csv", ["l_max", "n_r"])
    for l_max, n_r in ((0, 1), (0, 2), (0, 3), (0, 5), (1, 1), (1, 2), (1, 3), (1, 5), (2, 1), (2, 2)):
        if out.has(dict(l_max=l_max, n_r=n_r)):
            continue
        p, _, source = setup(l_max, n_r, "3S1")
        _, h1, h2 = majorana_form(hamiltonian_terms(p))
        pivots = {}

        def insert(m):
            while m:
                b = m.bit_length()
                if b not in pivots:
                    pivots[b] = m
                    return
                m ^= pivots[b]

        for Q in [*h1, *h2]:
            insert(to_mask(Q))
        rank = len(pivots)
        first = None
        for a, b in source:
            for A in ((2*a, 2*b), (2*a, 2*b + 1), (2*a + 1, 2*b), (2*a + 1, 2*b + 1)):
                first = first or to_mask(A)
                insert(to_mask(A) ^ first)
        out.append(dict(l_max=l_max, n_r=n_r, n_modes=p.n_modes, log2_group=rank,
                        log2_with_source=len(pivots)))
        print("bound", l_max, n_r, rank, len(pivots), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["error", "rows", "bound"])
    ap.add_argument("l_max", type=int, nargs="?")
    ap.add_argument("n_r", type=int, nargs="?")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--k-max", type=int)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--channel", choices=list(CHANNELS), default="3S1")
    ap.add_argument("--cut", choices=["factor", "rotation"], default="rotation")
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()
    if args.part == "bound":
        measure_bound()
    else:
        if args.l_max is None or args.n_r is None:
            ap.error("L_MAX and N_R are required")
        (measure_error if args.part == "error" else measure_rows)(args)
