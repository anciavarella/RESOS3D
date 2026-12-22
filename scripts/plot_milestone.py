"""Figures of the first milestone from data/stage6_*.csv. Existing figures are not overwritten.

    python scripts/plot_milestone.py [--out DIR]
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
from rlm3d.basis import Params  # noqa: E402
from rlm3d.estimator import momentum  # noqa: E402
from rlm3d.exact2b import RelativeBasis  # noqa: E402
from rlm3d.io import data_name  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402
from rlm3d.spectral import Spectrum  # noqa: E402
from rlm3d.tuning import SCATTERING_LENGTH, wigner_couplings  # noqa: E402

COLOR = {"3S1": "darkcyan", "1S0": "purple"}
NAME = {"3S1": r"$^3S_1$", "1S0": r"$^1S_0$"}
BASE = dict(a=1.0, wall=24.0, l_max=16.0, omega=4.0, eps=2.0)
E_LABEL, P_LABEL = r"$E$", r"$p\,\cot\delta$"


def load(part, **select):
    """Rows of a results file with numbers in place of text."""
    with open(ROOT/f"data/stage6_{part}.csv", newline="") as fh:
        rows = [{k: v if k in ("channel", "method") else float(v) for k, v in r.items()}
                for r in csv.DictReader(fh)]
    return [r for r in rows if all(r[k] == v for k, v in select.items())]


def column(rows, *keys):
    return [np.array([r[k] for r in rows]) for k in keys]


def reference(axes):
    """Phase shift of the accurate reference with both forms of the estimator."""
    for ch, a_s in SCATTERING_LENGTH.items():
        E, full, real = column(load("phase", **BASE, channel=ch), "E", "pcot_eps_re", "pcot")
        axes[0].axhline(-1/a_s, color=COLOR[ch])
        axes[0].plot(E, full, "o", color=COLOR[ch], label=NAME[ch])
        axes[0].plot(E, real, "^", color=COLOR[ch], mfc="none", label=NAME[ch] + r", Re$\,T^{-1}$")
        x = np.linspace(0.3, 20, 300)
        axes[1].plot(x, delta(-1/a_s, x), color=COLOR[ch])
        axes[1].plot(E, delta(full, E), "o", color=COLOR[ch], label=NAME[ch])
    axes[0].set_ylabel(P_LABEL)
    axes[1].set_ylabel(r"$\delta$ (degrees)")


def delta(pcot, E):
    return np.degrees(np.arctan2(momentum(E).real, pcot))


def dependence(axes):
    """l_max and omega at E = 5 and 10 MeV."""
    for ax, key in zip(axes, ("l_max", "omega")):
        for ch, a_s in SCATTERING_LENGTH.items():
            ax.axhline(-1/a_s, color=COLOR[ch])
            for E, mark in ((5.0, "o"), (10.0, "^")):
                rows = load("phase", **{k: v for k, v in BASE.items() if k != key}, channel=ch, E=E)
                x, y = column(sorted(rows, key=lambda r: r[key]), key, "pcot_eps_re")
                ax.plot(x, y, mark, ls="none", color=COLOR[ch], label=f"{NAME[ch]}, $E={E:g}$")
        ax.set_ylabel(P_LABEL)
    axes[0].set_xlabel(r"$l_{max}$")
    axes[1].set_xlabel(r"$\omega$")


def engine(axes):
    """Correlator and p cot(delta) of the fast engine at a = 2, l_max = 2, N_r = 5, dt = 0.0025."""
    p = wigner_couplings(Params(a=2.0, n_r=5, l_max=2, omega=4.0, c_s=0, c_t=0))
    R, t = RelativeBasis(p), np.linspace(0, 1, 401)
    for ch in ("3S1", "1S0"):
        with np.load(ROOT/"data"/data_name("correlator", ch, p, 0.0025, 2.0, "fast")) as f:
            times, x = f["times"], f["correlator"][:, 0]
        c = CHANNELS[ch].coupling(p)
        S = Spectrum(R.hamiltonian(c))
        exact = S.correlator(S.weights(R.vector(weight=c)), t)
        axes[0].plot(t, exact.real/exact[0].real, color=COLOR[ch])
        k = (times <= 1) & (np.arange(len(times)) % 10 == 0)
        axes[0].plot(times[k], x[k].real/x[0].real, "o", color=COLOR[ch], label=NAME[ch])
        rows = load("engine", a=2.0, l_max=2.0, T=2.0, dt=0.0025, channel=ch)
        E, y, z = column(rows, "E", "pcot_re", "exact_re")
        axes[1].plot(E, z, color=COLOR[ch])
        axes[1].plot(E, y, "o", color=COLOR[ch], label=NAME[ch])
    axes[0].set_xlabel("t")
    axes[0].set_ylabel(r"Re $C(t)/C(0)$")
    axes[1].set_ylabel(P_LABEL)


def center_of_mass(axes):
    """omega = 0 with the analytic factor against the penalty, and the mixing of 0s and 1s."""
    for ch, a_s in SCATTERING_LENGTH.items():
        rows = load("omega0", a=1.0, l_max=16.0, omega=4.0, eps=4.0, T=1.0, channel=ch)
        E, trap, free = column(rows, "E", "pcot_trap_re", "pcot_free_re")
        axes[0].axhline(-1/a_s, color=COLOR[ch])
        axes[0].plot(E, trap, "o", color=COLOR[ch], label=NAME[ch] + r", $\omega=4$")
        axes[0].plot(E, free, "^", color=COLOR[ch], label=NAME[ch] + r", $\omega=0$")
    for (c, mark), l_max in zip(aps.style_cycle(3), (4.0, 8.0, 16.0)):
        E, y = column(load("phase", **dict(BASE, l_max=l_max), channel="3S1"), "E", "mixing")
        axes[1].plot(E, y, marker=mark, ls="--", color=c, label=f"$l_{{max}}={l_max:g}$")
    axes[0].set_ylabel(P_LABEL)
    axes[1].set_ylabel(r"$|T_{1s,0s}/T_{0s,0s}|$")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT/"figures")
    ap.add_argument("--png", action="store_true", help="write a png preview next to each pdf")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    aps.use_style()
    for name, draw in (("phase_shift_reference_a1_l16_om4", reference),
                       ("pcot_lmax_omega_a1", dependence),
                       ("engine_exact_a2_l2_Nr5_dt0.0025", engine),
                       ("omega0_and_mixing_a1", center_of_mass)):
        path = args.out/(name + ".pdf")
        if path.exists():
            print(path, "exists and is kept")
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        draw(axes)
        for ax in axes:
            if not ax.get_xlabel():
                ax.set_xlabel(E_LABEL)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        if args.png:
            fig.savefig(path.with_suffix(".png"), dpi=70)
        print(path)
    for ch, a_s in SCATTERING_LENGTH.items():
        for r in load("phase", **BASE, channel=ch):
            if r["E"] in (1, 2, 5, 10, 15, 20):
                print(ch, r["E"], round(float(delta(r["pcot_eps_re"], r["E"])), 1),
                      round(float(delta(-1/a_s, r["E"])), 1), r["pcot_eps_re"])
