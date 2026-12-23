"""The scattering length and k cot(delta) of the quartet channel from the amplitudes of nd_phase.py (Stage 13).

    python scripts/nd_results.py

The files data/stage12_matrix_*.npz are read, and one row for each file and each number of momenta m is appended to
data/stage13_nd_results.csv. Rows that are in the file are skipped. The scattering length and the effective range are fitted to
k cot(delta) at E = 0.25, 0.5, 0.75, and 1 MeV with epsilon = 1 MeV. The rows with a = 0 contain the solution of the STM equation in
place of the lattice. a_fit and r_fit are the results of the same fit, and a_true is the scattering length without a fit.
The number of momenta in the file
is in the column computed, and the matrix of the LSZ reduction contains all of them, so that
the amplitudes of the first m momenta depend on it. The settled estimator uses m = 4. The momenta are proportional to 1/(wall + a), so the largest momentum k_max decreases with the wall at
fixed m, and the walls are also compared at equal k_max. No operator is truncated.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.nd_estimator import effective_range, on_shell_exchange  # noqa: E402
from rlm3d.three_body_continuum import ThreeBody  # noqa: E402

FIT = [0.25 + 1j, 0.5 + 1j, 0.75 + 1j, 1 + 1j]


def row(head, values, exact, k_max="", conv="", a_true=""):
    a, r = effective_range(FIT, values, exact)
    out = dict(head, k_max=k_max, a_fit=round(a, 4), r_fit=round(r, 4), a_true=a_true, converged=conv)
    for E, x in zip(FIT, values):
        out |= {f"re_{E.real:g}": round(x.real, 5), f"im_{E.real:g}": round(x.imag, 5)}
    return out


if __name__ == "__main__":
    exact = ThreeBody("quartet")
    out = ResultsFile(ROOT/"data/stage13_nd_results.csv", ["a", "l_max", "wall", "computed", "m"])
    rows = [row(dict(a=0.0, l_max=0, wall=0, computed=0, m=0), np.array([exact.k_cot_delta(E) for E in FIT]), exact,
                a_true=round(exact.scattering_length(), 4))]
    for path in sorted((ROOT/"data").glob("stage12_matrix_*.npz")):
        a, l_max, wall, computed = path.stem.split("_")[2:]
        d = np.load(path)
        which = [int(np.argmin(abs(d["E"] - E))) for E in FIT]
        for m in range(3, len(d["k"]) + 1):
            k, Z = d["k"][:m], d["Z"][:m]
            if Z.min() < 0.5:       # the pole of the pair and the nucleon was not found
                continue
            T = d["T"][:, :m, :m]*np.sqrt(np.outer(Z, Z))
            rows.append(row(dict(a=float(a), l_max=int(l_max), wall=int(wall), computed=int(computed), m=m),
                            np.array([on_shell_exchange(k, d["E"][i], exact, T[i]) for i in which]), exact, round(k[-1], 3),
                            f"{d['conv'][which].max():.0e}"))
    for x in rows:
        if not out.has(x):
            out.append(x)
            print(*x.values())
