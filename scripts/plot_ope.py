"""Figure of Stage 7 from data/stage7_ope_*.csv. An existing figure is not overwritten.

    python scripts/plot_ope.py [--out DIR] [--png]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/".claude/skills/plotstyle/assets")]

import anthony_style as aps  # noqa: E402
from rlm3d.continuum import Continuum, phase_shifts  # noqa: E402
from rlm3d.tuning import SCATTERING_LENGTH  # noqa: E402

COLOR = {"3S1": "darkcyan", "1S0": "purple"}
NAME = {"3S1": r"$^3S_1$", "1S0": r"$^1S_0$"}
BASE = dict(a=0.6, wall=24.0, l_max=12.0, omega=4.0, r_0=1.2, eps=2.0, tuning="forward")


def load(channel, **select):
    with open(ROOT/f"data/stage7_ope_{channel}.csv", newline="") as fh:
        rows = [{k: v if k in ("channel", "tuning", "krylov") else float(v or "nan")
                 for k, v in r.items()} for r in csv.DictReader(fh)]
    return [r for r in rows if all(r[k] == v for k, v in select.items())]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT/"figures")
    ap.add_argument("--png", action="store_true", help="write a png preview next to the pdf")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    path = args.out/"ope_phase_shift_and_deuteron_l12_om4_R1.2.pdf"
    if path.exists():
        sys.exit(f"{path} exists and is kept")
    aps.use_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    E = np.linspace(0.3, 20, 80)
    for ch in ("3S1", "1S0"):
        c = Continuum(ch, BASE["r_0"], SCATTERING_LENGTH[ch])
        ax.plot(E, [phase_shifts(c.p_cot_delta(e), e)[0] for e in E], color=COLOR[ch])
        rows = load(ch, **BASE)
        for est, mark, label in (("full", "o", "full"), ("point", "^", "point")):
            ax.plot([r["E"] for r in rows], [r[f"delta0_{est}"] for r in rows], mark, color=COLOR[ch],
                    mfc="none" if est == "point" else None, label=f"{NAME[ch]}, {label}")
        if ch == "3S1":
            bx.axhline(c.bound_state(), color=COLOR[ch])
    for tuning, color, mark in (("forward", "darkcyan", "o"), ("tau", "darkorange", "^")):
        rows = [r for r in load("3S1", **{k: v for k, v in BASE.items() if k not in ("a", "tuning")},
                                tuning=tuning) if r["E"] == 1.0]
        bx.plot([r["a"] for r in rows], [r["bound"] for r in rows], mark, color=color, label=tuning)
    ax.set_xlabel(r"$E$")
    ax.set_ylabel(r"$\delta$ (degrees)")
    bx.set_xlabel(r"$a$")
    bx.set_ylabel(r"$E_d$")
    ax.legend()
    bx.legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if args.png:
        fig.savefig(path.with_suffix(".png"), dpi=70)
    print(path)
