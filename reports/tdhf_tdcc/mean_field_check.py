"""Energy of one product state for the deuteron and for helium-4, and the largest weight of a product state in a packet of the exact deuteron.

Run from the root of the repository: python reports/tdhf_tdcc/mean_field_check.py
The boxes are cubic and periodic. The minimization starts from Gaussians, so that the energies are upper bounds of the minimum.
"""
import sys
from itertools import product

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.sparse.linalg import svds

sys.path.insert(0, ".")


def box(shape):
    """Positions and the differences with the smallest magnitude."""
    x, s = np.array(list(product(*map(range, shape)))), np.array(shape)
    return x, (x[:, None] - x[None] + s//2) % s - s//2


def product_energy(shape, t, c2, c3, A, widths=(0.5, 1, 2, 4)):
    """Minimum of A <h> + c2 sum phi^4 + c3 sum phi^6 in MeV and the largest phi^2."""
    x = np.array(list(product(*map(range, shape))))
    r2 = ((x - np.array(shape)//2)**2).sum(axis=1)

    def f(u):
        n = u @ u
        p = u/np.sqrt(n)
        y = p.reshape(shape)
        k = t*sum(2*y - np.roll(y, 1, i) - np.roll(y, -1, i) for i in range(len(shape)) if shape[i] > 1).ravel()
        g = 2*A*k + 4*c2*p**3 + 6*c3*p**5
        return A*p @ k + c2*np.sum(p**4) + c3*np.sum(p**6), (g - (g @ p)*p)/np.sqrt(n)

    fits = [minimize(f, np.exp(-r2/(2*w*w)) + 1e-4, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, ftol=1e-13)) for w in widths]
    best = min(fits, key=lambda r: r.fun)
    return best.fun, np.max(best.x**2)/(best.x @ best.x)


def exact_pair(shape, t, g):
    """Energy in MeV and relative wavefunction of the deuteron with momentum zero."""
    k = np.meshgrid(*[2*np.pi*np.arange(s)/s for s in shape], indexing="ij")
    e = sum(4*t*(1 - np.cos(q)) for q, s in zip(k, shape) if s > 1)
    E = -brentq(lambda b: g*np.mean(1/(-b - e)) - 1, 1e-9, 2*abs(g))
    psi = np.fft.ifftn(1/(e - E)).real
    return E, psi/np.linalg.norm(psi)


def product_weight(shape, a, t, g, W):
    """The two largest squared singular values of the deuteron with a Gaussian exp(-R^2/(2 W^2)) for the center of mass, W in fm."""
    psi, (x, d), s = exact_pair(shape, t, g)[1], box(shape), np.array(shape)
    c = np.where(x > s//2, x - s, x)*a
    near = (np.abs(c[:, None] - c[None]) <= s*a/2).all(axis=-1)
    M = psi.ravel()[np.ravel_multi_index((d % s).transpose(2, 0, 1), shape)]*near*np.exp(-(((c[:, None] + c[None])/2)**2).sum(axis=-1)/(2*W*W))
    return np.sort(svds(M/np.linalg.norm(M), k=2, return_singular_vectors=False)**2)[::-1].round(3).tolist()


if __name__ == "__main__":
    from rlm3d.dd_channels import scattering_params
    from rlm3d.sources import CHANNELS
    for a in (4.0, 3.0, 2.5, 2.0):
        p = scattering_params(a, 5, 0)
        g1, g0, d, t = CHANNELS["3S1"].coupling(p)/a**3, CHANNELS["1S0"].coupling(p)/a**3, p.d_3/a**6, p.hopping
        two, four = product_energy((12,)*3, t, g1, 0, 2), product_energy((12,)*3, t, 3*(g1 + g0), 4*d, 4)
        print(f"cube 12^3 a={a} g1={g1:.3f} g0={g0:.3f} D/a^6={d:.2f} deuteron product {two[0]:.3f} (largest occupation {two[1]:.3f}) exact {exact_pair((12,)*3, t, g1)[0]:.3f}"
              f" helium-4 product {four[0]:.2f} ({four[1]:.3f}) weights W=2,4,6 {[product_weight((10,)*3, a, t, g1, W) for W in (2, 4, 6)]}", flush=True)
