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


def results(**select):
    """The rows of the lattice for which the Lanczos steps change no amplitude by more than 10 percent.

    If several files contain the same m, the one with the smallest number of computed momenta is used.
    """
    rows = {}
    for r in sorted(load("stage13_nd_results.csv", **select), key=lambda r: -int(r["computed"])):
        if r["converged"] and float(r["converged"]) < 0.1:
            rows[r["a"], r["l_max"], r["wall"], r["m"]] = r
    return list(rows.values())


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def main_rows(**select):
    return sorted(results(**dict(dict(a=2.0, l_max=12, m=4), **select)), key=lambda r: float(r["wall"]))


def equal_momentum(target=0.325, width=0.015):
    """The rows with a = 2 fm and l_max = 12 with the largest momentum equal to the target within the width, one for each wall."""
    rows = [r for r in results(a=2.0, l_max=12) if abs(float(r["k_max"]) - target) < width]
    return sorted(rows, key=lambda r: float(r["wall"]))


def wall():
    """k cot(delta) at E + i MeV and the scattering length as a function of the wall, with the range of the numbers of momenta m >= 4."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    X = ThreeBody("quartet")
    sets = ((main_rows(), "o", None, -0.5, r"$m=4$"), (equal_momentum(), "s", None, 0.5, r"$k_{max}=0.32$"),
            (main_rows(l_max=16), "^", "none", 1.2, r"$m=4$, $l_{max}=16$"), (main_rows(a=1.5), "D", "none", -1.2, r"$m=4$, $a=1.5$"))
    for x, key, color, name in ((ax, "re_0.5", "darkcyan", r"$E=0.5$, "), (ax, "re_1", "darkorange", r"$E=1$, "), (bx, "a_fit", "darkcyan", "")):
        for rows, mark, face, shift, label in sets:
            if not rows:
                continue
            y = column(rows, key)
            error = None
            if mark != "s":
                every = [column([q for q in results(**{c: float(r[c]) for c in ("a", "l_max", "wall")})
                                 if int(q["m"]) >= 4], key) for r in rows]
                error = [y - [v.min() for v in every], [v.max() for v in every] - y]
            x.errorbar(column(rows, "wall") + shift, y, yerr=error, fmt=mark, color=color, mfc=face, capsize=3, label=name + label)
    for E, color in ((0.5, "darkcyan"), (1.0, "darkorange")):
        ax.axhline(X.k_cot_delta(E + 1j).real, color=color)
    bx.axhline(X.scattering_length(), color="purple", label="STM")
    bx.axhline(column(load("stage13_nd_results.csv", a=0.0), "a_fit")[0], color="purple", ls="--", label="STM, fit")
    ax.set_ylabel(r"$k\,\cot\delta$")
    ax.set_ylim(-0.235, -0.145)
    bx.set_ylabel(r"$a_{nd}$")
    bx.set_ylim(4.1, 5.9)
    for x in (ax, bx):
        x.set_xlabel("Wall")
        x.legend(fontsize=8, ncol=2, loc="upper right")
    return fig


def phase():
    """The phase shift at real energies from the fit of the effective range expansion at equal k_max."""
    fig, ax = plt.subplots(figsize=(6, 4))
    X = ThreeBody("quartet")
    E = np.linspace(0.02, 1.5, 60)
    k = X.momentum(E).real
    ax.plot(E, np.degrees(np.arctan2(k, [X.k_cot_delta(e).real for e in E])) - 180, color="purple", label="STM")
    e = np.arange(0.1, 1.01, 0.1)
    k = X.momentum(e).real
    for r, color, mark in zip(equal_momentum(), COLORS, "o^Dsv"):
        y = -1/float(r["a_fit"]) + float(r["r_fit"])*k**2/2
        ax.plot(e, np.degrees(np.arctan2(k, y)) - 180, mark, color=color, mfc="none", label=f"wall={r['wall']}")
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
    ax.set_xticks([0.0025, 0.005, 0.01, 0.02], ["0.0025", "0.005", "0.01", "0.02"])
    ax.minorticks_off()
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
