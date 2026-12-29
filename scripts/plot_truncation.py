"""Figures of the note on the tests of the truncation methods (writeup/truncation_note.tex), from data/explore_truncation.csv and data/explore_truncation_helium_*.npz.

    python scripts/plot_truncation.py

figures/truncation_error_nucleons_eps10.pdf     error of the response at epsilon = 10 MeV against the number of nucleons on 8 sites, for the baselines, the techniques that reduce the error, and the best closure of rank 1
figures/truncation_damping_eps10.pdf            error against the rate of the damping (A6) for 4 to 16 nucleons on 8 sites
figures/truncation_helium_a2_L4_eps10.pdf       response of the model of helium-4 for the rank 2 with lambda, with the corrected correlator, and with the divided evolution, against the exact response

An existing file is not overwritten.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/".claude/skills/plotstyle/assets")]

import anthony_style as aps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from measure_response import W, transform  # noqa: E402
from rlm3d.alpha_cubic import averaged_response  # noqa: E402

EPS = 10
NUCLEONS = (4, 8, 12, 16)


def rows():
    with open(ROOT/"data/explore_truncation.csv", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["g_0"] == "20.0" and r["state"] == "exact" and r["box"] == "2x2x2" and r["eps"] == str(EPS)]


def errors(data, technique):
    found = {int(r["A"]): 100*float(r["error"]) for r in data if r["technique"] == technique}
    return [found.get(A, np.nan) for A in NUCLEONS]


def nucleons(path):
    data = rows()
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    series = [("1:field", "Rank 1, field"), ("2:field", "Rank 2, field"), ("2:pairs", r"Rank 2, $\lambda$"), ("2:pairs+corrected", r"Rank 2, $\lambda$, corrected"), ("2:pairs+divided", r"Rank 2, $\lambda$, divided")]
    for (color, marker), (name, label) in zip(aps.style_cycle(len(series)), series):
        ax.plot(NUCLEONS, errors(data, name), color=color, marker=marker, ls="--", label=label)
    ax.plot(NUCLEONS, errors(data, "closure:1"), color="black", label="Best closure, rank 1")
    ax.set_xticks(NUCLEONS)
    ax.set_ylim(0, None)
    ax.set_xlabel("A")
    ax.set_ylabel("Error (percent)")
    ax.legend(fontsize=8)
    aps.save(fig, str(path))


def damping(path):
    data = rows()
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    for (color, marker), A in zip(aps.style_cycle(len(NUCLEONS)), NUCLEONS):
        pick = lambda name: [100*float(r["error"]) for r in data if r["technique"] == name and int(r["A"]) == A]
        y = [pick("2:pairs+damped"), pick("2:pairs+damped=0.5"), pick("2:pairs+damped=1"), pick("2:pairs+damped=2")]
        if all(y):
            ax.plot([0.5, 1, 2], [v[0] for v in y[1:]], color=color, marker=marker, ls="--", label=f"A={A}")
            ax.plot([0], y[0], color=color, marker=marker, mfc="none", ls="none")
            ax.axhline(pick("2:pairs")[0], color=color, lw=0.8)
    ax.set_xlabel(r"$\gamma/\gamma_{max}$")
    ax.set_ylabel("Error (percent)")
    ax.legend()
    aps.save(fig, str(path))


def helium(path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    with open(ROOT/"data/explore_truncation_helium.csv", newline="") as fh:
        times = {(r["q"], r["technique"]): float(r["T"]) for r in csv.DictReader(fh) if r["state"] == "product" and r["eps"] == str(EPS)}
    forms = [("2:pairs", r"Rank 2, $\lambda$", "purple", "^"), ("2:pairs+corrected", "Corrected", "darkorange", "D"), ("2:pairs+divided", "Divided", "darkcyan", "o")]
    for ax, q, title in zip(axes, ("011", "111"), (r"$q=1.11$ fm$^{-1}$", r"$q=1.36$ fm$^{-1}$")):
        for name, label, color, marker in forms:
            file = ROOT/f"data/explore_truncation_helium_a2_L4_q{q}_w2_dt0.01_{name.replace('+corrected', '').replace(':', '')}.npz"
            if not file.exists() or (q, name) not in times:
                continue
            d = np.load(file)
            c = d["product"]
            if c.ndim == 2:
                # the corrected correlator is C(0) - i times the integral of the second column
                t = d["t"]
                step = (c[1:, 1] + c[:-1, 1])/2*(t[1] - t[0])
                slope = np.gradient(c[:, 1], t, edge_order=2)
                step = step - (slope[1:] - slope[:-1])*(t[1] - t[0])**2/12
                c = c[0, 0] - 1j*np.concatenate([[0], np.cumsum(step)]) if name.endswith("corrected") else c[:, 0]
            ax.plot(W[::4], transform(d["t"], c, times[q, name], EPS)[::4], color=color, marker=marker, ls="none", label=label)
        ax.plot(W, averaged_response(d["energies"], d["weights"], W, EPS), color="black", label="Exact")
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"$S(q,\omega)$")
        ax.set_title(title, fontsize=16)
    axes[0].legend()
    aps.save(fig, str(path))


if __name__ == "__main__":
    aps.use_style()
    for name, draw in (("truncation_error_nucleons_eps10.pdf", nucleons), ("truncation_damping_eps10.pdf", damping), ("truncation_helium_a2_L4_eps10.pdf", helium)):
        path = ROOT/"figures"/name
        if path.exists():
            print(f"{name} exists")
        else:
            draw(path)
