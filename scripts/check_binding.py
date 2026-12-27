"""Upper bounds of the energies of nuclei with 4, 8, and 16 nucleons for the interaction of the model of helium-4 (rlm3d/alpha_cubic.py).

    python scripts/check_binding.py

Every energy is that of a determinant and therefore an upper bound. Rows are appended to data/explore_binding.csv, and items that are in the file are skipped.

part    fitted: the interaction that is fitted to helium-4, with the Hartree-Fock energy, the radius, and the number of nucleons at the site with the largest density
        repulsion: g_1 fitted to a pair with 0.4 MeV for a given g_0, with the exact energy and radius of helium-4 at L = 4 and the bound for 16 nucleons from one nucleon at every site of a block of 2 x 2 x 4 sites (28 pairs of neighbors)
        oxygen: g_1 for a given g_0 fitted to the Hartree-Fock energy of -127.6 MeV for 16 nucleons
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.alpha_cubic import Alpha, fit_potential, pair_coupling, potential, radius  # noqa: E402
from rlm3d.cubic import CubicParams  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.probe_cubic import hartree_fock, one_body  # noqa: E402

SPACING, NATURE = 2.0, {4: -28.3, 8: -56.5, 16: -127.6}


class Box:
    def __init__(self, L):
        self.p = CubicParams(SPACING, L, 0.0, 0.0)
        self.h, c = one_body(self.p), np.array(self.p.coordinates())
        self.x = ((c + L//2) % L - L//2)*SPACING

    def solve(self, g, A, widths=(1.2, 1.8, 2.5)):
        """Smallest energy, radius in fm, and largest number of nucleons at a site for different starting densities."""
        best, r2 = None, (self.x**2).sum(axis=1)
        for b in widths:
            s = np.exp(-r2/(2*b**2))
            q = np.linalg.qr(np.array([s, self.x[:, 2]*s, self.x[:, 0]*s, self.x[:, 1]*s][:A//4]).T)[0]
            phi, E = hartree_fock(self.h, potential(self.p, g), A//4, q @ q.T)
            d = (phi**2).sum(axis=1)
            if best is None or E < best[0]:
                best = E, float(np.sqrt(d @ r2/(A//4))), float(4*d.max())
        return best


if __name__ == "__main__":
    out = ResultsFile(ROOT/"data/explore_binding.csv", ["part", "L", "A", "g_0"])

    def write(part, L, A, g, E, r, site=""):
        item = dict(part=part, L=L, A=A, g_0=round(g[0], 3), g_1=round(g[1], 3), energy=round(E, 1), nature=NATURE[A], radius=round(r, 2) if r != "" else "", densest_site=round(site, 2) if site != "" else "")
        if not out.has(item):
            out.append(item)
        print(*(f"{k}={v}" for k, v in item.items()), flush=True)

    four = CubicParams(SPACING, 4, 0.0, 0.0)
    fitted = fit_potential(four, workers=4)
    boxes = {L: Box(L) for L in (4, 5, 6)}
    for L, B in boxes.items():
        for A in NATURE:
            write("fitted", L, A, fitted, *B.solve(fitted, A))
    for g_0 in (100.0, 200.0, 400.0):
        g = g_0, pair_coupling(four, g_0, 0.4)
        X = Alpha(four, g, 4)
        E, f = X.ground_state()
        write("repulsion", 4, 4, g, E, radius(four, f))
        write("repulsion", "", 16, g, 28*g[1] + 96*four.hopping, "")
    for g_0 in (0.0, 20.0):
        B = boxes[6]
        g_1 = brentq(lambda x: B.solve((g_0, x), 16, (1.8,))[0] - NATURE[16], -26.0, -3.0, xtol=0.01)
        write("oxygen", 6, 16, (g_0, g_1), *B.solve((g_0, g_1), 16, (1.8,)))
        E, f = Alpha(four, (g_0, g_1), 4).ground_state()
        write("oxygen", 4, 4, (g_0, g_1), E, radius(four, f))
