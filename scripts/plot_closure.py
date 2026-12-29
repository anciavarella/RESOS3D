"""Figures of the note on the closure with the metric of the nucleus (writeup/closure_note.tex), from data/explore_closure*.csv, data/explore_closure_helium_*.npz, and the data of the note on the truncation methods.

    python scripts/plot_closure.py

figures/closure_error_nucleons_eps10.pdf    error of the response at epsilon = 10 MeV against the number of nucleons on 8 sites, for the exact state
figures/closure_noise_eps10.pdf             error for the approximate state against the number of sampled positions, for (4, 8) and (16, 8)
figures/closure_helium_a2_L4_eps10.pdf      response of the model of helium-4 for the product state against the exact response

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
RULE = "noise:10"


def read(name, **values):
    with open(ROOT/"data"/name, newline="") as fh:
        return [r for r in csv.DictReader(fh) if all(r[k] == str(v) for k, v in values.items())]


def nucleons(path):
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    old = {(r["technique"], int(r["A"])): 100*float(r["error"]) for r in read("explore_truncation.csv", box="2x2x2", g_0="20.0", state="exact", eps=EPS)}
    new = {(r["set"], int(r["A"])): 100*float(r["error"]) for r in read("explore_closure.csv", box="2x2x2", g_0="20.0", state="exact", eps=EPS, generator="hamiltonian")}
    series = [(old, "2:pairs", r"Rank 2, $\lambda$"), (old, "2:pairs+divided", r"Rank 2, $\lambda$, divided"), (new, "P1", "Projection, P1"), (new, "P2n", "Projection, P2n"), (new, "P2", "Projection, P2")]
    for (color, marker), (data, name, label) in zip(aps.style_cycle(len(series)), series):
        ax.plot(NUCLEONS, [data.get((name, A), np.nan) for A in NUCLEONS], color=color, marker=marker, ls="--", label=label)
    ax.set_xticks(NUCLEONS)
    ax.set_ylim(0, None)
    ax.set_xlabel("A")
    ax.set_ylabel("Error (percent)")
    ax.legend(fontsize=8)
    aps.save(fig, str(path))


def noise(path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, A in zip(axes, (4, 16)):
        for (color, marker), name in zip(aps.style_cycle(3), ("P1", "P2n", "P2")):
            rows = sorted(read("explore_closure_noise.csv", box="2x2x2", A=A, set=name, state="correlated", form="symmetric", rule=RULE, eps=EPS), key=lambda r: int(r["samples"]))
            if rows:
                mean, top = (np.array([100*float(r[k]) for r in rows]) for k in ("error_mean", "error_max"))
                ax.errorbar([int(r["samples"]) for r in rows], mean, yerr=[0*mean, top - mean], color=color, marker=marker, ls="--", label=name)
                ax.axhline(100*float(rows[0]["error_exact"]), color=color, lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Samples")
        ax.set_ylabel("Error (percent)")
        ax.set_title(f"A={A}", fontsize=16)
    axes[0].legend()
    fig.subplots_adjust(wspace=0.25)
    aps.save(fig, str(path))


def helium(path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    times = {r["q"]: float(r["T"]) for r in read("explore_truncation_helium.csv", technique="2:pairs", state="product", eps=EPS)}
    for ax, q, title in zip(axes, ("011", "111"), (r"$q=1.11$ fm$^{-1}$", r"$q=1.36$ fm$^{-1}$")):
        d = np.load(ROOT/f"data/explore_truncation_helium_a2_L4_q{q}_w2_dt0.01_2pairs.npz")
        ax.plot(W[::4], transform(d["t"], d["product"][:, 0], times[q], EPS)[::4], color="purple", marker="^", ls="none", label=r"Rank 2, $\lambda$")
        for name, color, marker in (("P1", "darkorange", "D"), ("P2n", "darkcyan", "o")):
            d = np.load(ROOT/f"data/explore_closure_helium_a2_L4_q{q}_{name}_product.npz")
            ax.plot(W[::4], transform(d["t"], d["correlator"], d["t"][-1], EPS)[::4], color=color, marker=marker, ls="none", label=f"Projection, {name}")
        ax.plot(W, averaged_response(d["energies"], d["weights"], W, EPS), color="black", label="Exact")
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"$S(q,\omega)$")
        ax.set_title(title, fontsize=16)
    axes[0].legend()
    fig.subplots_adjust(wspace=0.25)
    aps.save(fig, str(path))


if __name__ == "__main__":
    aps.use_style()
    for name, draw in (("closure_error_nucleons_eps10.pdf", nucleons), ("closure_noise_eps10.pdf", noise), ("closure_helium_a2_L4_eps10.pdf", helium)):
        path = ROOT/"figures"/name
        if path.exists():
            print(f"{name} exists")
        else:
            draw(path)
            print(f"{name} written")
