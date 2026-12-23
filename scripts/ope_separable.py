"""Number of separable terms of the regulated one pion exchange in the relative motion of two nucleons.

    python scripts/ope_separable.py

The eigenvalues eta of (E - H_0)^-1 V_pi at the energy of the deuteron are computed for 1S0 and 3S1-3D1. Each eigenvector gives one separable term of V_pi,
and the magnitude of eta is the size of its contribution to the Born series. The rows are appended to data/explore_ope_separable.csv.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.basis import HBARC, M_N  # noqa: E402
from rlm3d.continuum import SPIN_WAVES, potential  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.tuning import E_DEUTERON  # noqa: E402


def eigenvalues(channel, r_0, energy, n, r_max=30.0):
    """The eigenvalues in the order of decreasing magnitude, with n radial points for each partial wave."""
    h = r_max/(n + 1)
    r = h*np.arange(1, n + 1)
    waves, V = SPIN_WAVES[channel], potential(r, channel, r_0)
    lap = (2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))/h**2
    K = np.kron(np.eye(len(waves)), HBARC**2/M_N*lap - energy*np.eye(n))
    K += np.diag(np.concatenate([HBARC**2/M_N*L*(L + 1)/r**2 for L in waves]))
    W = np.block([[np.diag(v) for v in row] for row in V])
    w = eigh(-W, K, eigvals_only=True)
    return w[np.argsort(-np.abs(w))]


if __name__ == "__main__":
    out = ResultsFile(ROOT/"data/explore_ope_separable.csv", ["channel", "r_0", "energy", "points"])
    for channel in SPIN_WAVES:
        for points in (400, 800):
            row = dict(channel=channel, r_0=1.2, energy=E_DEUTERON, points=points)
            if out.has(row):
                continue
            w = eigenvalues(channel, 1.2, E_DEUTERON, points)
            row.update({f"above_{x:g}": int((np.abs(w) > x).sum()) for x in (0.1, 0.03, 0.01)}, **{f"eta_{i + 1}": round(w[i], 4) for i in range(8)})
            out.append(row)
            print(row)
