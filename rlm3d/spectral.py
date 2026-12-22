"""Correlators from the complete spectrum of a small Hamiltonian.

A correlator is sum_k w_k exp(-i E_k t). The interpolating operator is local, so the energies of the
sum extend to the largest energies of the lattice, and a uniform time grid would need a very
small step. With the spectrum the integral over a finite time is evaluated without a time grid.
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from .basis import HBARC


class Spectrum:
    """Energies and eigenvectors of a real symmetric Hamiltonian in MeV."""

    def __init__(self, H):
        self.energies, self.vectors = la.eigh(H.toarray() if sp.issparse(H) else H)

    def weights(self, left, right=None):
        """w_k = <left|k><k|right> for real vectors."""
        a = self.vectors.T @ left
        return a*(a if right is None else self.vectors.T @ right)

    def correlator(self, w, times):
        return np.exp(-1j*np.outer(times, self.energies)) @ w

    def transform(self, w, E, eps, shift, t_max=np.inf):
        """-i int_0^t_max dt exp(i (E + shift + i eps) t) C(t)."""
        d = E + shift + 1j*eps - self.energies
        f = 1.0 if np.isinf(t_max) else 1 - np.exp(1j*d*t_max)
        return np.sum(w*f/d)

    def transform_divided(self, w, energies, eps, t_max, factor):
        """The same integral with C(t) divided by the function factor(t) and shift = 0.

        A composite Gauss-Legendre rule with 20 points per interval is used, and the phase of the
        largest energy changes by at most 15 in one interval.
        """
        n = int(np.ceil(t_max*np.abs(self.energies[w != 0]).max()/15)) + 1
        x, g = np.polynomial.legendre.leggauss(20)
        h = t_max/n
        out = np.zeros(len(energies), complex)
        z = np.asarray(energies) + 1j*eps
        # all intervals have the same nodes, so the phases of the nodes and of the starts factorize
        nodes = (x + 1)*h/2
        inner = np.exp(-1j*np.outer(nodes, self.energies))*w
        for block in np.array_split(np.arange(n)*h, max(1, n//200)):
            C = np.exp(-1j*np.outer(block, self.energies)) @ inner.T
            t = block[:, None] + nodes
            f = C/factor(t)*g*h/2
            out += -1j*np.array([np.sum(f*np.exp(1j*q*t)) for q in z])
        return out


def one_nucleon(p):
    """Hamiltonian and 0s source of one nucleon with l = 0 in the penalty with A = 1.

    The penalty is m omega^2 r^2/2, so the energy of the center of mass is that of the nucleon, which
    is 3 omega/2 in the continuum. The source is the oscillator ground state for the mass m_N.
    """
    r = p.a*np.arange(1, p.n_r + 1)
    kin = HBARC**2/(2*p.m_n*p.a**2)
    H = (np.diag(2*kin + p.m_n*p.omega**2*r**2/(2*HBARC**2))
         - kin*(np.eye(p.n_r, k=1) + np.eye(p.n_r, k=-1)))
    v = r*np.exp(-p.m_n*p.omega*r**2/(2*HBARC**2))
    return H, v/np.linalg.norm(v)
