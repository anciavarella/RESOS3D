"""Figures of Stage 13 from data/stage13_*.csv. Existing figures are kept.

    python scripts/plot_nd.py [--out DIR] [--png]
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
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402

COLORS = ("darkcyan", "darkorange", "green", "blue", "black")


def load(name, **select):
    with open(ROOT/"data"/name, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if all(float(r[k]) == v for k, v in select.items())]


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def main_rows(**select):
    return sorted(load("stage13_nd_results.csv", **dict(dict(a=2.0, l_max=12, m=4), **select)), key=lambda r: float(r["wall"]))


def wall():
    """k cot(delta) at E + i MeV and the scattering length as a function of the wall."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    X = ThreeBody("quartet")
    sets = ((dict(), "o", None, r"$a=2$, $l_{max}=12$"), (dict(l_max=16), "^", "none", r"$a=2$, $l_{max}=16$"),
            (dict(a=1.5), "D", "none", r"$a=1.5$, $l_{max}=12$"))
    for E, color in ((0.5, "darkcyan"), (1.0, "darkorange")):
        ax.axhline(X.k_cot_delta(E + 1j).real, color=color)
        for select, mark, face, label in sets:
            rows = main_rows(**select)
            ax.plot(column(rows, "wall"), column(rows, f"re_{E:g}"), mark, color=color, mfc=face, label=f"E={E:g}, {label}")
    bx.axhline(X.scattering_length(), color="purple", label="STM")
    bx.axhline(column(load("stage13_nd_results.csv", a=0.0), "a_fit")[0], color="purple", ls="--", label="STM, fit")
    for select, mark, face, label in sets:
        rows = main_rows(**select)
        bx.plot(column(rows, "wall"), column(rows, "a_fit"), mark, color="darkcyan", mfc=face, label=label)
    ax.set_ylabel(r"$k\,\cot\delta$")
    bx.set_ylabel(r"$a_{nd}$")
    bx.set_ylim(4, 6)
    for x in (ax, bx):
        x.set_xlabel("Wall")
        x.legend(fontsize=8)
    return fig


def phase():
    """The phase shift at real energies from the fit of the effective range expansion."""
    fig, ax = plt.subplots(figsize=(6, 4))
    X = ThreeBody("quartet")
    E = np.linspace(0.02, 2.0, 60)
    k = X.momentum(E).real
    ax.plot(E, np.degrees(np.arctan2(k, [X.k_cot_delta(e).real for e in E])) - 180, color="purple", label="STM")
    e = np.arange(0.1, 1.01, 0.1)
    k = X.momentum(e).real
    for r, color, mark in zip([main_rows()[0], main_rows()[-1]], ("darkorange", "darkcyan"), ("^", "o")):
        y = -1/float(r["a_fit"]) + float(r["r_fit"])*k**2/2
        ax.plot(e, np.degrees(np.arctan2(k, y)) - 180, mark, color=color, label=f"wall={r['wall']}")
    ax.set_xlabel(r"$E$")
    ax.set_ylabel(r"$\delta$ (degrees)")
    ax.legend()
    return fig


def engine():
    """Error of the amplitude from the propagation as a function of the time step."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for (n, l), color, mark in zip(((8, 1), (6, 2), (8, 2), (12, 2), (6, 3)), COLORS, "o^Dsv"):
        rows = [r for r in load("stage13_nd_engine.csv", n_r=n, l_max=l, delta=0.0) if r["dt"] != "extrapolated"]
        rows.sort(key=lambda r: float(r["dt"]))
        ax.plot(column(rows, "dt"), column(rows, "err_T_0.5"), marker=mark, ls="--", color=color, label=rf"$N_r={n}$, $l_{{max}}={l}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"$|\Delta\, T|/|T|$")
    ax.legend(fontsize=8)
    return fig


FIGURES = {"nd_quartet_wall_om1_eps1": wall, "nd_quartet_phase_shift_a2_l12_om1": phase, "nd_engine_error_a2_om1_T6": engine}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT/"figures")
    ap.add_argument("--png", action="store_true", help="write a png preview next to the pdf")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    aps.use_style()
    for name, draw in FIGURES.items():
        path = args.out/f"{name}.pdf"
        if path.exists():
            print(f"{path} exists and is kept")
            continue
        fig = draw()
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        if args.png:
            fig.savefig(path.with_suffix(".png"), dpi=60)
        print(path)
