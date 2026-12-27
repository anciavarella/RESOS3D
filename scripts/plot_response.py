"""Figure of the density response of a model of helium-4 on the cubic lattice from the files data/explore_response_*.npz.

    python scripts/plot_response.py

The response is averaged over epsilon = 10 MeV, and the correlators of the probe are used up to T = 0.4 MeV^-1. The figure is figures/response_alpha_a2_L4_eps10.pdf, and an existing file is not overwritten.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/".claude/skills/plotstyle/assets")]

import anthony_style as aps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from measure_response import W, transform  # noqa: E402
from rlm3d.alpha_cubic import averaged_response  # noqa: E402

EPS, T = 10, 0.4
FORMS = [("1none", "Free", "darkorange", "D"), ("1field", "Mean field", "purple", "^"), ("2field", "Two-body and mean field", "darkcyan", "o")]

if __name__ == "__main__":
    path = ROOT/"figures/response_alpha_a2_L4_eps10.pdf"
    if path.exists():
        sys.exit(f"{path.name} exists")
    aps.use_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, q, title in zip(axes, ("011", "111"), (r"$q=1.11$ fm$^{-1}$", r"$q=1.36$ fm$^{-1}$")):
        for form, label, color, marker in FORMS:
            d = np.load(ROOT/f"data/explore_response_a2_L4_q{q}_w2_dt0.01_{form}.npz")
            ax.plot(W[::4], transform(d["t"], d["corr"], T, EPS)[::4], color=color, marker=marker, ls="none", label=label)
        ax.plot(W, averaged_response(d["energies"], d["weights"], W, EPS), color="black", label="Exact")
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"$S(q,\omega)$")
        ax.set_title(title, fontsize=16)
    axes[0].legend()
    aps.save(fig, str(path))
