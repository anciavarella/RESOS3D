"""Time-dependent Hartree-Fock with one orbital for every nucleon on the cubic lattice (TDHF_TDCC_PLAN.md).

The orbitals phi[i, x] of the nucleons i with the components s_i satisfy i d phi_i/dt = [h + Gamma_s(x)] phi_i with

    Gamma_s(x) = sum_s' g[s, s'] rho_s'(x) + d sum_{s' < s'', both different from s} rho_s'(x) rho_s''(x).

The contact interaction does not act between nucleons of the same component, so that no exchange term occurs. The symmetric step contains the exact hopping and the phase of Gamma, which does not change the densities, so that the energy changes only due to the time step.
"""
import numpy as np
from scipy.optimize import minimize

from .collision_box import envelope, summary


class TDHF:
    def __init__(self, box, components):
        self.box, self.components = box, np.array(components)
        S = box.n_components
        self.g = np.array(box.g)
        i = np.ogrid[:S, :S, :S]
        self.three = box.d*((i[0] != i[1]) & (i[0] != i[2]) & (i[1] != i[2]))
        self.one = (self.components[None] == np.arange(S)[:, None]).astype(float)           # [component, nucleon]

    def densities(self, phi):
        return self.one @ np.abs(phi)**2

    def field(self, rho):
        return self.g @ rho + np.einsum("stu,tx,ux->sx", self.three, rho, rho)/2

    def interaction(self, rho):
        return np.einsum("st,sx,tx->", self.g, rho, rho)/2 + np.einsum("stu,sx,tx,ux->", self.three, rho, rho, rho)/6

    def energy(self, phi):
        return float(np.einsum("ix,xy,iy->", phi.conj(), self.box.h, phi, optimize=True).real + self.interaction(self.densities(phi)))

    def evolve(self, phi, dt, n):
        full, half = self.box.hopping(dt), self.box.hopping(dt/2)
        phi = phi @ half
        for k in range(n):
            phi = phi*np.exp(-1j*dt*self.field(self.densities(phi)))[self.components]
            phi = phi @ (full if k < n - 1 else half)
        return phi

    def observables(self, phi):
        """The observables of collision_box.summary. The distribution over the halves is that of independent nucleons in the eigenstates of the projection of the orbitals onto the first half."""
        box, half = self.box, np.ones(1)
        gamma = np.einsum("si,ix,iy->sxy", self.one, phi, phi.conj(), optimize=True)
        for s in range(box.n_components):
            u = phi[self.components == s]
            for p in np.linalg.eigvalsh((u.conj()*box.half) @ u.T):
                half = np.convolve(half, [1 - p, p])
        rho = self.densities(phi)
        pairs = (np.sum(rho.sum(axis=0)**2) - np.sum(rho**2))/2
        return {k: np.real(v) for k, v in summary(box, gamma, half, pairs, self.interaction(rho)).items()}

    def minimum(self, start, tol=1e-12):
        """Real orbitals with the lowest energy for one nucleon of each component, all in the same orbital, and its energy. start[x] is a localized function."""
        if len(set(self.components)) < len(self.components):
            raise ValueError("one nucleon of each component is required")

        def f(u):
            n = np.sqrt(u @ u)
            p = np.tile(u/n, (len(self.components), 1))
            G = self.field(self.densities(p))
            d = sum(2*(self.box.h @ v + G[s]*v) for v, s in zip(p, self.components))
            return self.energy(p), (d - (d @ p[0])*p[0])/n
        r = minimize(f, start, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, ftol=tol, gtol=1e-9))
        return np.tile(r.x/np.linalg.norm(r.x), (len(self.components), 1)), r.fun


def boosted(box, phi, z, q):
    """The orbitals multiplied by exp(i q r_z), where r_z is the shortest distance from z."""
    f = envelope(box, z, q, 1e6)
    return phi*(f/np.abs(f))


def largest_product(psi, starts=4, seed=1, tol=1e-10, steps=300):
    """Orbitals phi[i, x] of the product state of four different nucleons with the largest weight in psi[x1, x2, x3, x4], and the weights from all starting points."""
    rng, N, found = np.random.default_rng(seed), psi.shape[0], []
    for _ in range(starts):
        u = rng.normal(size=(4, N)) + 1j*rng.normal(size=(4, N))
        u, old = u/np.linalg.norm(u, axis=1)[:, None], 0
        for _ in range(steps):
            for first in (0, 2):                            # the nucleons first and first + 1 for fixed orbitals of the other two
                rest = np.outer(u[2 - first], u[3 - first]).ravel().conj().astype(psi.dtype)
                M = (psi.reshape(N*N, -1) @ rest if first == 0 else rest @ psi.reshape(N*N, -1)).reshape(N, N)
                a, w, b = np.linalg.svd(M)
                u[first], u[first + 1] = a[:, 0], b[0]
            if abs(w[0]**2 - old) < tol:
                break
            old = w[0]**2
        found.append((w[0]**2, u))
    return max(found, key=lambda f: f[0])[1], np.array([f[0] for f in found])
