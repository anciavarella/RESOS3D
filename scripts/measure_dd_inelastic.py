"""Inelastic scattering of two deuterons on the cubic lattice from operator propagation (DD_SCATTERING_PLAN.md).

    python scripts/measure_dd_inelastic.py tune A_FM L
    python scripts/measure_dd_inelastic.py exact A_FM L S
    python scripts/measure_dd_inelastic.py window A_FM L S
    python scripts/measure_dd_inelastic.py truncate A_FM L S --source SOURCE [--truncations NAME ...] [--dt DT] [--t-max T] [--delta DELTA] [--seconds S]
    python scripts/measure_dd_inelastic.py amplitudes A_FM L S
    python scripts/measure_dd_inelastic.py summary

Status (2026-12-29). The parts are not written, and each of them ends with an error that names the section of the plan.

tune        fits D to the triton and appends to data/explore_dd_inelastic_couplings.csv
exact       saves the exact correlators of all channels and shells in data/explore_dd_inelastic_exact_S<S>_a<a>_L<L>.npz
window      applies both estimators to the exact correlators that are cut at T = 0.2, 0.4, 1 MeV^-1 and at the end, and appends to data/explore_dd_inelastic_window.csv
truncate    saves the correlators of each truncation in data/explore_dd_inelastic_S<S>_a<a>_L<L>_<truncation>_<source>_dt<dt>_T<T>_del<delta>.npz with : replaced by -, and appends the errors of the correlators to data/explore_dd_inelastic_error.csv
amplitudes  applies both estimators to all files of truncate and appends to data/explore_dd_inelastic_amplitudes.csv
summary     prints the errors of the inelastic amplitudes of all truncations
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.dd_truncated import SOURCES, TRUNCATIONS, parse  # noqa: E402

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
    sys.exit(f"the part {args.part} is not written, see {STAGES[args.part]} of DD_SCATTERING_PLAN.md")
