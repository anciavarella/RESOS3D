"""Figures of the note on separately evolved operators from data/explore_nd_separate.csv, data/explore_dd_separate_*.npz, data/explore_dd_separate.csv, and data/explore_pair_field.csv. Existing figures are kept.

    python scripts/plot_separate.py [--out DIR] [--png]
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
sys.path[:0] = [str(ROOT/".claude/skills/plotstyle/assets")]

import anthony_style as aps  # noqa: E402


def load(name, **select):
    with open(ROOT/"data"/name, newline="") as fh:
        return [r for r in csv.DictReader(fh) if all(r[k] == v for k, v in select.items())]


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def neutron_deuteron():
    """Error of the amplitudes from weight 3, and error of the interpolation with the amplitudes of the continuum, for l_max = 6 and a wall at 18 fm."""
    fig, (left, right) = plt.subplots(1, 2, figsize=aps.figsize(2))
    for (color, marker), (source, label) in zip(aps.style_cycle(2), (("point", "Pair at a point"), ("deuteron", "Deuteron"))):
        rows = load("explore_nd_separate.csv", l_max="6", source=source, form="weight3", E="0.5")
        left.plot(column(rows, "eps"), column(rows, "damp"), color=color, marker=marker, ls="--", label=label)
        rows = [r for r in rows if float(r["eps"]) <= 4]
        right.plot(column(rows, "eps"), column(rows, "f_interp"), color=color, marker=marker, ls="--", label=label)
    left.set_ylabel("Error of T")
    right.set_ylabel("Interpolation Error of f")
    for ax in (left, right):
        ax.set_yscale("log")
        ax.set_xlabel(r"$\epsilon$")
        ax.legend()
    return fig


def two_deuterons():
    """Error of the connected correlator for l_max = 4 and a wall at 16 fm, and error of the amplitudes."""
    fig, (left, right) = plt.subplots(1, 2, figsize=aps.figsize(2))
    d = np.load(ROOT/"data/explore_dd_separate_deuteron_2_4_16.npz")
    connected = d["exact"] - d["exact_disc"]
    size = lambda x: np.abs(x).max(axis=(1, 2))
    use = (d["t"] > 0) & (d["t"] < 1.05)
    for (color, marker), weight in zip(aps.style_cycle(3), (3, 4, 5)):
        error = size(d[f"weight{weight}"] - d[f"weight{weight}_disc"] - connected)/size(connected)
        left.plot(d["t"][use], error[use], color=color, marker=marker, ls="--", label=f"Weight {weight}")
        rows = load("explore_dd_separate.csv", l_max="4", wall="16.0", form=f"weight{weight}")
        right.plot(column(rows, "eps"), column(rows, "dT"), color=color, marker=marker, ls="--", label=f"Weight {weight}")
    left.set_xlabel("t")
    left.set_ylabel("Error of the Correlator")
    right.set_xlabel(r"$\epsilon$")
    right.set_ylabel("Error of T")
    for ax in (left, right):
        ax.axhline(1, color="grey", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.legend()
    return fig


def mean_field():
    """Error of the connected correlator of two deuterons for l_max = 1 and 2 with a wall at 8 fm."""
    fig, axes = plt.subplots(1, 2, figsize=aps.figsize(2), sharey=True)
    for ax, l_max, dt in zip(axes, ("1", "2"), ("0.02", "0.0125")):
        for (color, marker), (form, label, step) in zip(aps.style_cycle(3), (("weight5", r"$\hat{c}$, weight 5", ""), ("weight4", r"$\hat{c}\hat{c}$, deleted", ""), ("3:second", r"$\hat{c}\hat{c}$, mean field", dt))):
            rows = sorted(load("explore_pair_field.csv", l_max=l_max, n_r="4", form=form, dt=step), key=lambda r: float(r["t"]))
            rows = [r for r in rows if float(r["t"]) > 0]
            ax.plot(column(rows, "t"), column(rows, "error"), color=color, marker=marker, ls="--", label=label)
        ax.axhline(1, color="grey", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("Error of the Correlator")
        ax.set_title(r"$l_{max}=%s$" % l_max, fontsize=16)
        ax.legend()
    return fig


FIGURES = {"separate_nd_amplitude_l6_wall18": neutron_deuteron, "separate_dd_weight_l4_wall16": two_deuterons, "separate_dd_mean_field_wall8": mean_field}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT/"figures")
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    aps.use_style()
    for name, draw in FIGURES.items():
        path = args.out/f"{name}.{'png' if args.png else 'pdf'}"
        if path.exists():
            print(path.name, "exists")
            continue
        fig = draw()
        fig.tight_layout()
        aps.save(fig, str(path))
        print(path)
