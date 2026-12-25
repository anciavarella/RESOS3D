"""Figures of the note on the Majorana propagation from data/stage14_error.csv, data/stage15_lost.csv, and
data/explore_mean_field.csv. Existing figures are kept.

    python scripts/plot_majorana.py [--out DIR] [--png]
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

NONE = dict(scale="1.0", cut="rotation", delta_inner="0.0", k_max="", u_max="", u_step="")
CAPS = dict(NONE, u_max="4", u_step="2")


def load(name, **select):
    with open(ROOT/"data"/name, newline="") as fh:
        return [r for r in csv.DictReader(fh) if all(r[k] == v for k, v in select.items())]


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def error_and_rows():
    fig, (left, right) = plt.subplots(1, 2, figsize=aps.figsize(2))
    series = [("2", NONE, "8 modes"), ("2", CAPS, "8 modes, caps"), ("3", NONE, "12 modes"), ("3", CAPS, "12 modes, caps")]
    for (color, marker), (n_r, rule, label) in zip(aps.style_cycle(4), series):
        rows = [r for r in load("stage14_error.csv", l_max="0", n_r=n_r, **rule) if float(r["t"]) == 1]
        left.plot(column(rows, "mean_rows"), column(rows, "max_err"), color=color, marker=marker, ls="none", label=label)
    left.axhline(0.01, color="grey", ls="--", lw=0.8)
    left.set_xlim(8, 6e5)
    left.set_xlabel("Monomials")
    for (color, marker), delta in zip(aps.style_cycle(3), ("0.001", "0.0001", "1e-05")):
        rows = sorted(load("stage14_error.csv", l_max="1", n_r="5", delta=delta, **NONE), key=lambda r: float(r["t"]))
        rows = [r for r in rows if float(r["t"]) <= 0.2]
        right.plot(column(rows, "t"), column(rows, "max_err"), color=color, marker=marker, ls="--",
                   label=r"$\delta_c=10^{%d}$" % round(np.log10(float(delta))))
    right.set_xlabel("t")
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("Error")
        ax.legend()
    return fig


def truncation_record():
    fig, axes = plt.subplots(1, 2, figsize=aps.figsize(2), sharex=True, sharey=True)
    data = load("stage15_lost.csv")
    x = np.array([1e-8, 10])
    for ax, key, label in zip(axes, ("direct", "hs"), ("Truncation Record", r"$\sqrt{W}$")):
        for (color, marker), n_r in zip(aps.style_cycle(3), "235"):
            rows = [r for r in data if r["n_r"] == n_r]
            ax.plot(column(rows, "max_err"), column(rows, key), color=color, marker=marker, ls="none", ms=3, alpha=0.5, label=f"{4*int(n_r)} modes")
        ax.plot(x, x, color="black")
        for f in (3, 1/3):
            ax.plot(x, f*x, color="black", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Error")
        ax.set_ylabel(label)
        ax.legend()
    axes[0].set_xlim(1e-7, 10)
    axes[0].set_ylim(1e-7, 10)
    axes[1].tick_params(labelleft=True)
    fig.subplots_adjust(wspace=0.25)
    return fig


def mean_field():
    fig, (left, right) = plt.subplots(1, 2, figsize=aps.figsize(2))
    data = [r for r in load("explore_mean_field.csv", channel="3S1") if r["max_err"] and float(r["t"]) == 1]
    fixed = [r for r in data if r["l_max"] == "0" and r["dt"] == "0.005"]
    series = [("Removal", ("delete_uf", "k2_delete", "k4_delete", "k6_delete")), ("Mean field", ("mean_uf", "k4_mean", "k6_mean", "k8_mean")),
              (r"Mean field, $k_{max}=2$", ("k2_mean",)), (r"Local, $\hat{Z}_j$", ("paired_mean",)), (r"Local, $\hat{Z}_j$ and $\hat{\gamma}_{2j+1}$", ("all",))]
    for (color, marker), (label, rules) in zip(aps.style_cycle(5), series):
        rows = [r for r in fixed if r["rule"] in rules]
        left.plot(column(rows, "mean_rows")/column(rows, "pair_states"), column(rows, "max_err"), color=color, marker=marker,
                  ls="none", label=label)
    left.axhline(0.01, color="grey", ls="--", lw=0.8)
    left.set_xlabel("Monomials per Amplitude")
    left.set_xscale("log")
    for (color, marker), (rule, label) in zip(aps.style_cycle(4), (
            ("k2_mean", r"$k_{max}=2$"), ("k2_rotated", r"$k_{max}=2$, corrected"),
            ("k4_mean", r"$k_{max}=4$"), ("k4_rotated", r"$k_{max}=4$, corrected"))):
        rows = sorted((r for r in data if r["l_max"] == "1" and r["n_r"] == "1" and r["rule"] == rule and r["delta"] == "1e-06"),
                      key=lambda r: float(r["dt"]))
        right.plot(column(rows, "dt"), column(rows, "max_err"), color=color, marker=marker, ls="--", label=label)
    right.set_xlabel("dt")
    right.set_xlim(0, None)
    right.set_ylim(0, None)
    left.set_yscale("log")
    for ax in (left, right):
        ax.set_ylabel("Error")
        ax.legend(fontsize=8)
    fig.subplots_adjust(wspace=0.25)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT/"figures")
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    aps.use_style()
    for name, draw in (("majorana_error_rows_a2_om4", error_and_rows), ("majorana_truncation_record_l0", truncation_record),
                       ("majorana_mean_field_a2_om4", mean_field)):
        path = args.out/(name + (".png" if args.png else ".pdf"))
        if path.exists():
            print(path, "exists")
            continue
        fig = draw()
        fig.savefig(path, bbox_inches="tight")
        print(path)
