"""Figures of the exact correlators of two deuterons with S = 2 in large boxes, for writeup/dd_inelastic_note.tex.

    python scripts/plot_dd_large.py

dd_large_resos.pdf    |S| from RESOS with epsilon = 0.5 MeV and the degree 1 of the interpolation in the momentum, below the breakup (data/explore_dd_large_momentum.csv)
dd_large_packets.pdf  |S| from packets that are separated at t = 0, for the energies with |S_free - 1| < 0.08 (data/explore_dd_large_separated.csv)

Existing files are not overwritten."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/".claude"/"skills"/"plotstyle"/"assets")]

import anthony_style as aps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DATA, COLORS = ROOT/"data", ("darkcyan", "purple", "darkorange", "green", "blue", "black")
BREAKUP = 2.2246


def rows(name):
    with open(DATA/name) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    path = ROOT/"figures"/name
    if path.exists():
        print(path.name, "exists")
    else:
        aps.save(fig, str(path))


def resos():
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    data = [x for x in rows("explore_dd_large_momentum.csv") if x["degree"] == "1" and float(x["eps"]) == 0.5 and float(x["E"]) < BREAKUP]
    sizes = sorted({(float(x["a"]), int(x["L"])) for x in data}, key=lambda s: -s[0]*s[1])
    for i, (a, L) in enumerate(sizes):
        line = sorted((float(x["E"]), abs(complex(x["S_0"]))) for x in data if (float(x["a"]), int(x["L"])) == (a, L))
        ax.plot(*zip(*line), color=COLORS[i % 6], marker=aps.MARKERS[i % 4], ls="--" if i < 6 else ":", label=f"La={a*L:g}, a={a:g}")
    ax.axhline(1, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("E")
    ax.set_ylabel(r"$|S|$")
    ax.legend(fontsize=8)
    save(fig, "dd_large_resos.pdf")


def packets():
    fig, ax = plt.subplots(figsize=aps.figsize(1))
    groups = {}
    for x in rows("explore_dd_large_separated.csv"):
        if x["L"] == "12" and float(x["fraction"]) in (1.0, 1.25):
            groups.setdefault((float(x["a"]), float(x["E_packet"])), {}).setdefault(float(x["E"]), []).append((abs(complex(x["S"])), abs(complex(x["S_free"]) - 1)))
    used = [k for k in sorted(groups, key=lambda k: (-k[0], k[1])) if any(max(y[1] for y in v) < 0.08 for v in groups[k].values())]
    color = dict(zip(sorted({k[0] for k in used}, reverse=True), COLORS))
    for k in used:
        points = sorted((E, sum(y[0] for y in v)/2, abs(v[0][0] - v[1][0])/2) for E, v in groups[k].items() if max(y[1] for y in v) < 0.08)
        E, S, error = zip(*points)
        first = min(u[1] for u in used if u[0] == k[0]) == k[1]
        ax.errorbar(E, S, yerr=error, color=color[k[0]], marker="o" if first else "D", ls="none", capsize=0, label=f"a={k[0]:g}, packet {k[1]:g}")
    ax.axhline(1, color="grey", ls="--", lw=0.8)
    ax.axvline(BREAKUP, color="grey", ls="--", lw=0.8)
    ax.set_ylim(0.85, 1.12)
    ax.set_xlabel("E")
    ax.set_ylabel(r"$|S|$")
    ax.legend(fontsize=8)
    save(fig, "dd_large_packets.pdf")


if __name__ == "__main__":
    aps.use_style()
    resos()
    packets()
