"""Ground state and exact density response of four different nucleons (helium-4) on the periodic cubic lattice.

The interaction does not depend on spin and isospin (Wigner SU(4) symmetry), so that the ground state is symmetric in the positions, psi(x_1, x_2, x_3, x_4), and one component of the state is sufficient. With an attractive contact
interaction for pairs alone, the four nucleons are at one site. The interaction is therefore distributed over neighboring sites, with g_0 for two nucleons at one site and g_1 for two nucleons at neighboring sites. For a given energy of
the nucleus and binding energy of a pair, both are determined (fit_potential). This is a model of helium-4 at a fixed spacing and not a prediction.

The probe is Theta_q = sum_x exp(-i q x) n_x with the density n_x of all nucleons. The response is that of a nucleus at rest,

    C(t) = <Psi| Theta_q(t) Theta_q^dag |Psi> = sum_n |<n| Theta_q^dag |Psi>|^2 exp(-i (E_n - E_0) t),
    S(w) = -(1/pi) Im [-i int_0^inf dt exp(i (w + i epsilon) t) C(t)],

which is the sum of the strengths at the excitation energies E_n - E_0, each averaged with a Lorentz function with the half width epsilon.

A state with the total momentum K is exp(i K x_1) f(x_2 - x_1, x_3 - x_1, x_4 - x_1), and f has L^9 elements.
"""
import numpy as np
import scipy.fft as fft
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize
from scipy.sparse.linalg import LinearOperator, eigsh


def potential(p, g):
    """V[x, y] for all pairs of sites."""
    c, L = np.array(p.coordinates()), p.L
    d = np.abs(c[:, None] - c[None, :])
    d = np.minimum(d, L - d).sum(axis=-1)
    return g[0]*(d == 0) + g[1]*(d == 1)


class Alpha:
    """Four different nucleons with the interaction (g_0, g_1) in MeV for every pair on the lattice of p, of which only the spacing, the size, and the mass are used."""

    def __init__(self, p, g, workers=1):
        self.p, self.g, self.workers = p, g, workers
        L, N = p.L, p.n_sites
        self.shape = (L,)*9
        self.V = potential(p, g)                        # V[x, y] for two sites
        self.e = 2*p.hopping*(1 - np.cos(2*np.pi*np.arange(L)/L))
        self.k = np.ogrid[tuple(slice(L) for _ in range(9))]
        v, one = self.V[0], np.ones(N)
        self.pairs = (np.einsum("i,j,m->ijm", v, one, one) + np.einsum("i,j,m->ijm", one, v, one) + np.einsum("i,j,m->ijm", one, one, v)
                      + self.V[:, :, None] + self.V[:, None, :] + self.V[None, :, :]).reshape(self.shape)

    def kinetic(self, K):
        """Kinetic energies for the total momentum K in units of 2 pi/(L a)."""
        k, L, e = self.k, self.p.L, self.e
        return sum(e[q] for q in k) + sum(e[(K[i] - k[i] - k[i + 3] - k[i + 6]) % L] for i in range(3))

    def apply(self, f, kinetic):
        f = f.reshape(self.shape)
        y = fft.ifftn(kinetic*fft.fftn(f, workers=self.workers), workers=self.workers)
        return (y if np.iscomplexobj(f) else y.real) + self.pairs*f

    def ground_state(self):
        """Energy in MeV and the real positive function f with sum f^2 = 1."""
        T, n = self.kinetic((0, 0, 0)), int(np.prod(self.shape))
        H = LinearOperator((n, n), matvec=lambda x: self.apply(x, T).ravel(), dtype=float)
        e, v = eigsh(H, k=1, which="SA", v0=np.exp(-self.pairs.ravel()/50), tol=1e-10)
        f = v[:, 0]*np.sign(v[:, 0].sum())
        return float(e[0]), f.reshape(self.shape)

    def probe(self, f, q):
        """Theta_q^dag |Psi> with the total momentum q, relative to the first nucleon."""
        x = np.arange(self.p.L)
        phase = lambda r: np.exp(2j*np.pi*sum(q[i]*x[self.k[3*r + i]] for i in range(3))/self.p.L)
        return f*(1 + phase(0) + phase(1) + phase(2))

    def response(self, f, q, steps=150):
        """Excitation energies relative to zero (the energy of the ground state is not subtracted) and strengths of Theta_q^dag |Psi> from the Lanczos recursion."""
        T, v, old, alpha, beta = self.kinetic(q), self.probe(f, q), None, [], []
        norm = np.vdot(v, v).real
        v = v/np.sqrt(norm)
        for _ in range(steps):
            w = self.apply(v, T)
            alpha.append(np.vdot(v, w).real)
            w = w - alpha[-1]*v - (beta[-1]*old if old is not None else 0)
            beta.append(np.sqrt(np.vdot(w, w).real))
            if beta[-1] < 1e-9:
                break
            old, v = v, w/beta[-1]
        e, u = eigh_tridiagonal(alpha, beta[:-1])
        return e, norm*u[0]**2

    def full(self, f):
        """The normalized function psi[x_1, x_2, x_3, x_4] of all sites for a state with total momentum zero."""
        L, N = self.p.L, self.p.n_sites
        c = np.array(self.p.coordinates())
        d = ((c[None, :] - c[:, None]) % L) @ np.array([L*L, L, 1])         # site of x_j - x_1
        f = f.reshape(N, N, N)
        return np.array([f[np.ix_(r, r, r)] for r in d])/np.sqrt(N)


def pair_coupling(p, g_0, binding, L=32):
    """The coupling g_1 for which two nucleons on a large lattice with the spacing of p have the binding energy in MeV."""
    c = np.cos(2*np.pi*np.arange(L)/L)
    C = c[:, None, None] + c[None, :, None] + c[None, None, :]
    G, h = 1/(-binding - 4*p.hopping*(3 - C)), 2*C/np.sqrt(6)       # h is the state of the six neighbors with the symmetry of the cube
    a, b, d = G.mean(), (G*h).mean(), (G*h*h).mean()
    return brentq(lambda g: (1 - a*g_0)*(1 - d*g) - b**2*g_0*g, -400.0, -1e-3)


def fit_potential(p, energy=-28.3, binding=0.4, workers=1):
    """The couplings (g_0, g_1) in MeV for the energy of the nucleus on the lattice of p and the binding energy of a pair on a large lattice.

    The value of 0.4 MeV is between the bound state in 3S1 and the virtual state in 1S0.
    """
    f = lambda g_0: Alpha(p, (g_0, pair_coupling(p, g_0, binding)), workers).ground_state()[0] - energy
    g_0 = brentq(f, -20.0, 60.0, xtol=1e-3)
    return g_0, pair_coupling(p, g_0, binding)


def averaged_response(energies, weights, w, eps):
    """S(w) for the excitation energies and strengths."""
    return np.array([np.sum(weights*eps/np.pi/((x - energies)**2 + eps**2)) for x in w])


def radius(p, f):
    """Root mean square distance of a nucleon from the center of mass in fm, from the distances of the pairs with the shortest periodic image."""
    x = np.minimum(np.arange(p.L), p.L - np.arange(p.L))**2
    k = np.ogrid[tuple(slice(p.L) for _ in range(9))]
    return p.a*np.sqrt(3/8*sum(np.sum(f**2*x[k[i]]) for i in range(3)))


def jastrow_state(alpha):
    """The state prod_{i < j} F(|x_i - x_j|) with the lowest energy, where F has one value for each distance on the lattice that is not related to another one by a symmetry.

    Returns the energy in MeV, the normalized function f of Alpha.ground_state, the distances in units of a, and ln F (with the largest value 0).
    """
    p, T, N = alpha.p, alpha.kinetic((0, 0, 0)), alpha.p.n_sites
    c = np.array(p.coordinates())
    d = np.abs(c[:, None] - c[None])
    d = np.sort(np.minimum(d, p.L - d), axis=-1)
    kinds, index = np.unique(d.reshape(-1, 3), axis=0, return_inverse=True)
    index, r = index.reshape(N, N), np.sqrt((kinds**2).sum(axis=1))

    def state(values):
        F = np.exp(np.append(values, 0.0))[index]
        f = np.einsum("i,j,k,ij,ik,jk->ijk", F[0], F[0], F[0], F, F, F, optimize=True).reshape(alpha.shape)
        return f/np.linalg.norm(f)

    def energy(values):
        f = state(values)
        return float(np.vdot(f, alpha.apply(f, T)))
    result = minimize(energy, 0.35*(r[-1] - r[:-1]), method="BFGS", options=dict(maxiter=80, gtol=1e-3))
    values = np.append(result.x, 0.0)
    alpha.pair_function = np.exp(values - values.max())[index]           # F[x, y] for the sampled positions of sampled_cubic.py
    return float(result.fun), state(result.x), r, values - values.max()
