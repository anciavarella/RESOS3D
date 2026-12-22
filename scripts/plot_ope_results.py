"""Figures of Stage 9 from data/stage8_ope_error.csv and data/stage9_ope_*.csv. Existing figures are kept.

    python scripts/plot_ope_results.py [--out DIR] [--png]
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
BASE = dict(a=0.6, wall=24.0, l_max=16.0, omega=4.0, r_0=1.2, eps=2.0)


def load(path, **select):
    with open(ROOT/"data"/path, newline="") as fh:
        rows = [{k: v if k == "channel" else float(v or "nan") for k, v in r.items()}
                for r in csv.DictReader(fh)]
    return [r for r in rows if all(r[k] == v for k, v in select.items())]


def results(channel, **change):
    return load(f"stage9_ope_{channel}.csv", **dict(BASE, **change))


def column(rows, key):
    return [r[key] for r in rows]


def phase(wall=24.0):
    """Phase shifts, 3D1, and the mixing angle at the settled parameters for one position of the wall."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    E = np.linspace(0.3, 20, 80)
    for ch in ("3S1", "1S0"):
        c = Continuum(ch, BASE["r_0"], SCATTERING_LENGTH[ch])
        x = np.array([phase_shifts(c.p_cot_delta(e), e) for e in E])
        rows = results(ch, wall=wall)
        ax.plot(E, x[:, 0], color=COLOR[ch])
        for tag, mark, face in (("single", "^", "none"), ("coupled", "o", None)):
            ax.plot(column(rows, "E"), column(rows, f"delta0_{tag}"), mark, color=COLOR[ch], mfc=face,
                    label=f"{NAME[ch]}, {tag}")
        if ch == "3S1":
            for i, key, color, label in ((1, "delta2", "darkorange", r"$\delta(^3D_1)$"),
                                         (2, "mix", "green", r"$\epsilon_1$")):
                bx.plot(E, x[:, i], color=color)
                for tag, mark, face in (("single", "^", "none"), ("coupled", "o", None)):
                    bx.plot(column(rows, "E"), column(rows, f"{key}_{tag}"), mark, color=color, mfc=face,
                            label=f"{label}, {tag}")
    ax.set_ylabel(r"$\delta$ (degrees)")
    bx.set_ylabel("Angle (degrees)")
    for x in (ax, bx):
        x.set_xlabel(r"$E$")
        x.legend()
    return fig


def mixing():
    """Deviation from the continuum for several omega, with and without the excited states."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, ch in zip(axes, ("3S1", "1S0")):
        for w, color in zip((2.0, 4.0, 8.0), ("darkcyan", "purple", "darkorange")):
            rows = results(ch, omega=w)
            for tag, mark, face in (("single", "^", "none"), ("coupled", "o", None)):
                ax.plot(column(rows, "E"), column(rows, f"dist_{tag}"), marker=mark, ls="--", color=color,
                        mfc=face, label=rf"$\omega={w:g}$, {tag}")
        ax.set_title(NAME[ch])
        ax.set_xlabel(r"$E$")
        ax.set_ylabel(r"$|\Delta\, (p K^{-1})_{00}|$")
        ax.set_ylim(0, 0.075)
        ax.legend(fontsize=8)
    return fig


def engine():
    """p K^-1 from the fast engine and from the exact correlators in the same basis.

    The data have five decimals, so differences below 1e-5 are drawn at 1e-5.
    """
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    for ch in ("3S1", "1S0"):
        rows = {dt: load("stage8_ope_error.csv", a=1.0, n_r=10.0, l_max=2.0, T=2.0, channel=ch, dt=dt)
                for dt in (0.0025, 0.00125)}
        E, x, y = (np.array(column(rows[0.00125], k)) for k in ("E", "pk", "pk_exact"))
        z = np.array(column(rows[0.0025], "pk"))
        ax.plot(E, y, color=COLOR[ch])
        ax.plot(E, (4*x - z)/3, "o", color=COLOR[ch], label=NAME[ch])
        for v, mark, label in ((z, "^", "dt=0.0025"), (x, "D", "dt=0.00125"), ((4*x - z)/3, "o", "extrapolated")):
            bx.plot(E, np.maximum(np.abs(v - y), 1e-5), marker=mark, ls="--", color=COLOR[ch], label=f"{NAME[ch]}, {label}")
    ax.set_ylabel(r"$(p K^{-1})_{00}$")
    bx.set_ylabel(r"$|\Delta\, (p K^{-1})_{00}|$")
    bx.set_yscale("log")
    bx.set_ylim(6e-6, 0.3)
    for x in (ax, bx):
        x.set_xlabel(r"$E$")
    ax.legend()
    bx.legend(fontsize=8, ncol=2)
    return fig


def deuteron():
    """Energy of the deuteron as a function of a and of R_0."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    exact = {r: Continuum("3S1", r, SCATTERING_LENGTH["3S1"]).bound_state() for r in np.linspace(1, 1.2, 5)}
    ax.axhline(exact[1.2], color="purple", label="Continuum")
    for l, color, mark in ((12.0, "darkcyan", "o"), (16.0, "darkorange", "^")):
        rows = [r for a in (0.5, 0.6, 0.75, 1.0) for r in results("3S1", a=a, l_max=l) if r["E"] == 1.0]
        ax.plot(column(rows, "a"), column(rows, "bound"), mark, color=color, label=rf"$l_{{max}}={l:g}$")
    bx.plot(list(exact), list(exact.values()), color="purple", label="Continuum")
    rows = [r for x in (1.0, 1.1, 1.2) for r in results("3S1", r_0=x, l_max=12.0) if r["E"] == 1.0]
    bx.plot(column(rows, "r_0"), column(rows, "bound"), "o", color="darkcyan", label=r"$l_{max}=12$")
    ax.set_xlabel(r"$a$")
    bx.set_xlabel(r"$R_0$")
    for x in (ax, bx):
        x.set_ylabel(r"$E_d$")
        x.legend()
    return fig


FIGURES = {"ope_phase_shifts_a0.6_l16_om4_R1.2": phase,
           "ope_phase_shifts_a0.6_l16_om4_R1.2_wall36": lambda: phase(36.0),
           "ope_cm_mixing_a0.6_l16_R1.2": mixing,
           "ope_engine_exact_a1_l2_Nr10_T2": engine, "ope_deuteron_energy_om4": deuteron}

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
