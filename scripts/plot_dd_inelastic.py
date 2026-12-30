"""Figures of the note on the inelastic scattering of two deuterons (writeup/dd_inelastic_note.tex), from the files data/explore_dd_inelastic_*.

    python scripts/plot_dd_inelastic.py [A_FM] [L]

figures/dd_inelastic_packets_exact.pdf                  |S|^2 of the elastic channel for S = 2 from packets with the exact correlators against the energy, for the largest boxes
figures/dd_inelastic_correlator_error_S<S>_a<a>_L<L>.pdf   error of the correlators relative to the connected correlator against the time, for the lowest shell of two deuterons as the source
figures/dd_inelastic_amplitude_S<S>_a<a>_L<L>.pdf          inelastic probability from RESOS against epsilon for the truncations, with the exact correlators at the same last time

A and L select the box of the last two (default 4 and 3). An existing file is not overwritten.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/".claude/skills/plotstyle/assets")]

import anthony_style as aps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from measure_dd_inelastic import exact_name  # noqa: E402
from rlm3d.dd_window import load_exact  # noqa: E402

DATA, FIGURES = ROOT/"data", ROOT/"figures"
SHOWN = ("majorana-merge:4", "majorana-mean:4", "separate:3:separate", "separate:3:separate+half", "pair:2:second", "pair:3:second")


def table(name):
    with open(DATA/f"explore_dd_inelastic_{name}.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def packets(path):
    rows = [r for r in table("window") if r["estimator"] == "packet" and r["T"] == "inf" and r["S"] == "2" and r["S_div"]]
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    boxes = [(a, L) for a, L in (("4", "5"), ("4", "6"), ("3", "6"), ("2.5", "6"), ("2", "6")) if any((r["a"], r["L"]) == (a, L) for r in rows)]
    for (color, marker), (a, L) in zip(aps.style_cycle(len(boxes)), boxes):
        use = sorted((float(r["E"]), abs(complex(r["S_div"]))**2) for r in rows if (r["a"], r["L"]) == (a, L))
        ax.plot(*zip(*use), color=color, marker=marker, ls="--", label=f"a={a}, L={L}")
    ax.axhline(1, color="grey", ls="--", lw=0.8)
    ax.axvline(2.2246, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("E")
    ax.set_ylabel(r"$|S_{11}|^2$")
    ax.legend()
    aps.save(fig, str(path))


def correlators(path, a, L, S):
    ref = load_exact(exact_name(a, L, S))[0]
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    for (color, marker), name in zip(aps.style_cycle(len(SHOWN)), SHOWN):
        found = list(DATA.glob(f"explore_dd_inelastic_S{S}_a{a:g}_L{L}_{name.replace(':', '-')}_deuteron_dt*_del1e-05.npz"))
        if not found:
            continue
        d = np.load(found[0])
        t, C = d["times"], d["C"]
        if len(t) < 3:
            continue
        exact = ref.values(t)[:, d["final"]][:, :, 0]
        connected = exact - np.exp(-1j*np.outer(t, [ref.initial[0][3]]))*np.array([1.0*(ref.final[i][:2] == ref.initial[0][:2]) for i in d["final"]])
        ax.semilogy(t[1:], np.linalg.norm(C[:, :, 0] - exact, axis=1)[1:]/np.linalg.norm(connected, axis=1)[1:], color=color, label=name)
    ax.axhline(0.1, color="grey", ls="--", lw=0.8)
    ax.set_ylim(1e-3, 10)
    ax.set_xlabel("t")
    ax.set_ylabel("Relative error")
    ax.legend(fontsize=8)
    aps.save(fig, str(path))


def amplitudes(path, a, L, S, E="1", degree="0", time="0.2"):
    quantity = "P_sum" if S == 2 else "P_transfer"
    rows = [r for r in table("amplitudes") if r["estimator"] == "resos" and float(r["a"]) == a and int(r["L"]) == L and int(r["S"]) == S and r["source"] == "deuteron" and r["E"] == E and r["degree"] == degree
            and float(r["delta"]) == 1e-5 and r[quantity] and (r["t_max"] == time or r["t_max"] == "inf" and abs(float(r["t_used"]) - float(time)) < 0.03)]
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    names = [n for n in SHOWN if any(r["truncation"] == n for r in rows)]
    styles = dict(zip(SHOWN, aps.style_cycle(len(SHOWN))))          # the colors are those of the figure of the correlators
    for n, name in enumerate(names):
        color, marker = styles[name]
        use = sorted((r for r in rows if r["truncation"] == name), key=lambda r: float(r["eps"]))
        eps = [float(r["eps"]) for r in use]
        if n == 0:
            ax.plot(eps, [float(r[quantity + "_exact"]) for r in use], color="grey", label="Exact")
            ax.plot(eps, [float(r[quantity + "_zero"]) for r in use], color="grey", ls="--", label="Zero")
        ax.plot(eps, [float(r[quantity]) for r in use], color=color, marker=marker, ls="none", label=name)
    ax.set_xlabel(r"$\epsilon$")
    ax.set_yscale("log")
    ax.set_ylabel("Inelastic Probability")
    ax.legend(fontsize=8)
    aps.save(fig, str(path))


if __name__ == "__main__":
    a, L = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0, int(sys.argv[2]) if len(sys.argv) > 2 else 3
    aps.use_style()
    jobs = [(FIGURES/"dd_inelastic_packets_exact.pdf", packets, ())]
    for S in (2, 0):
        jobs += [(FIGURES/f"dd_inelastic_{name}_S{S}_a{a:g}_L{L}.pdf", f, (a, L, S)) for name, f in (("correlator_error", correlators), ("amplitude", amplitudes))]
    for path, f, args in jobs:
        if path.exists():
            print(path.name, "exists")
            continue
        f(path, *args)
        print(path.name)
